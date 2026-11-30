"""Benchmark response reuse across edited selections on the prepared-raster runner.

Run from the repository root with python -m benchmarks.response_fit_reuse.
The candidate exists only in this experiment. Both arms resample, screen,
calibrate and write their own five TIFFs with the production implementation.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import fields, replace
from pathlib import Path
import pickle
import platform
import statistics
import tempfile
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd
from pyproj import Transformer
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
import sklearn
from shapely.geometry import box
from threadpoolctl import threadpool_limits

from scripts import habitat_condition, habitat_training
from scripts.prepared_rasters import RasterBand
from scripts.prepared_runner import run_habitat_condition


def build_fixture(directory, size, reference_vector):
    """Write aligned 500 m inputs with a tile missing from the original stack."""
    x, y = Transformer.from_crs(4326, 6933, always_xy=True).transform(-89.8, 44.6)
    left = round((x - size * 250) / 64000) * 64000
    top = round((y + size * 250) / 64000) * 64000
    transform = from_origin(left, top, 500, 500)
    aoi = box(left + 10, top - size * 500 + 10, left + size * 500 - 10, top - 10)
    profile = dict(driver="GTiff", crs="EPSG:6933", transform=transform,
                   height=size, width=size, count=1, tiled=True, blockxsize=128, blockysize=128)
    rows, cols = np.indices((size, size))
    if reference_vector is None:
        reference = ((rows // 7 + 3 * (cols // 9)) % 13 == 0).astype("uint8")
    else:
        import pyogrio

        geometries = pyogrio.read_dataframe(reference_vector, columns=[]).to_crs(6933).geometry
        reference = rasterize(geometries.dropna(), out_shape=rows.shape, transform=transform,
                              default_value=1, fill=0, dtype="uint8")
    ref_path = directory / "references.tif"
    with rasterio.open(ref_path, "w", **profile, dtype="uint8") as dst:
        dst.write(reference, 1)

    predictor_names = [f"p{i:02d}" for i in range(1, 20)] + ["landform"]
    response_names = [f"r{i:02d}" for i in range(1, 19)]
    rng = np.random.default_rng(85)
    gap_size = min(128, max(8, size // 5))
    gaps = slice(2 * gap_size, 3 * gap_size)
    bands = {}
    for i, name in enumerate([*predictor_names, *response_names, "extended"]):
        if name == "landform":
            values = ((cols // 11 + rows // 17) % 5).astype("float32")
        else:
            values = (0.1 * i + np.sin((cols + 10 * i) / (30 + i))
                      + np.cos((rows - 4 * i) / (21 + i))
                      + 0.15 * rng.normal(size=rows.shape)).astype("float32")
        if name != "extended":
            values[gaps, gaps] = -9999
        values[2, 3] = 0
        path = directory / f"{name}.tif"
        with rasterio.open(path, "w", **profile, dtype="float32", nodata=-9999) as dst:
            dst.write(values, 1)
        bands[name] = RasterBand(name, path)
    return ([bands[n] for n in predictor_names], [bands[n] for n in response_names],
            bands["extended"], RasterBand("reference", ref_path), aoi)


def reuse_responses(previous, previous_config, fit_responses, hits):
    """Wrap the existing validation loop, preserving exact ordered row identity."""
    def validate(prepared, names, config, on_fold_complete):
        old = previous.prepared_data
        current = prepared.table
        # The grid, sources, sampler settings and software are fixed in this experiment.
        # Row identity and the actual observed values can still change on that grid.
        columns = ["row", "column", "reference_site", "area_weight_m2", "spatial_fold",
                   "usable_for_gam", *prepared.retained_predictor_names]
        same_design = (
            config == previous_config
            and prepared.retained_predictor_names == old.retained_predictor_names
            and prepared.continuous_predictor_names == old.continuous_predictor_names
            and prepared.categorical_predictor_name == old.categorical_predictor_name
            and current[columns].equals(old.table[columns])
        )
        misses = []
        for name in names:
            if not (same_design and name in previous.responses
                    and current[name].equals(old.table[name])):
                misses.append(name)
                continue
            hits.append(name)
            # Training diagnostics must contain the currently selected columns.
            reference = (current["usable_for_gam"] & current["reference_site"].eq(1)
                         & np.isfinite(current[name]))
            yield name, replace(previous.responses[name], training_table=current.loc[reference].copy())
        if misses:
            yield from fit_responses(prepared, tuple(misses), config, on_fold_complete)
    return validate


def run_arm(output, predictors, responses, reference, aoi, config, previous=None):
    """Time the complete scientific call and count actual per-response ridge solves."""
    solves = Counter()
    hits = []
    solve = habitat_condition.fit_responses_on_shared_rows

    def count_solves(training_table, names, *args, **kwargs):
        solves.update(names)
        return solve(training_table, names, *args, **kwargs)

    stage_seconds = defaultdict(float)
    stage = "sample"
    started = last = perf_counter()

    def progress(phase, completed, total):
        nonlocal last, stage
        stages = {"Selecting sample pixels": "sample", "Reading sample values": "sample",
                  "Preparing model samples": "screen", "Fitting response models": "fit",
                  "Calibrating reference departures": "calibrate", "Predicting raster windows": "maps"}
        now = perf_counter()
        stage_seconds[stage] += now - last
        stage, last = stages[phase], now

    with ExitStack() as stack:
        stack.enter_context(patch.object(habitat_condition, "fit_responses_on_shared_rows", count_solves))
        if previous is not None:
            candidate = reuse_responses(*previous, habitat_training._fit_validated_responses, hits)
            stack.enter_context(patch.object(habitat_training, "_fit_validated_responses", candidate))
        run = run_habitat_condition(
            predictors, responses, reference, aoi, output, config,
            categorical_predictor_name="landform", samples_per_class_per_block=100,
            random_seed=42, tile_size_pixels=128, window_size_pixels=256,
            covariance_shrinkage=0.1, progress=progress,
        )
    end = perf_counter()
    stage_seconds[stage] += end - last
    stage_seconds["total"] = end - started
    return run, set(hits), solves, stage_seconds


def verify_outputs(fresh, candidate):
    """Compare sampling, fits, calibration and every reopened raster against the fresh run."""
    left, right = fresh.fitted, candidate.fitted
    for attr in ("table", "block_summary", "predictor_coverage"):
        pd.testing.assert_frame_equal(getattr(left.prepared_data, attr), getattr(right.prepared_data, attr),
                                      check_exact=True)
    pd.testing.assert_frame_equal(left.response_coverage, right.response_coverage, check_exact=True)
    assert left.predictor_names == right.predictor_names and tuple(left.responses) == tuple(right.responses)
    for name, expected in left.responses.items():
        actual = right.responses[name]
        pd.testing.assert_frame_equal(expected.fold_metrics, actual.fold_metrics, check_exact=True)
        pd.testing.assert_frame_equal(expected.training_table, actual.training_table, check_exact=True)
        assert expected.overall_metrics == actual.overall_metrics
        for attr in ("out_of_fold_expected", "observed_minus_expected", "standardized_departure"):
            np.testing.assert_array_equal(getattr(expected, attr), getattr(actual, attr))
    for field in fields(left.reference_distribution):
        np.testing.assert_array_equal(getattr(left.reference_distribution, field.name),
                                      getattr(right.reference_distribution, field.name))
    for name in ("reference_similarity", "expected_reference", "observed_minus_expected",
                 "standardized_deviation", "inference_status"):
        with rasterio.open(getattr(fresh, name)) as a, rasterio.open(getattr(candidate, name)) as b:
            assert a.profile == b.profile and a.descriptions == b.descriptions and a.tags() == b.tags()
            for _, window in a.block_windows(1):
                np.testing.assert_array_equal(a.read(window=window), b.read(window=window))
                np.testing.assert_array_equal(a.read_masks(window=window), b.read_masks(window=window))


def benchmark(directory, size, repeats, reference_vector):
    predictors, responses, extended, reference, aoi = build_fixture(directory, size, reference_vector)
    block_size = min(25000, max(2000, size * 500 // 12))
    config = habitat_training.IntegrityConfiguration(
        fold_count=5, sampling_block_size_meters=block_size, validation_block_size_meters=2 * block_size,
        minimum_predictor_coverage=.8, maximum_row_missing_fraction=.2, minimum_response_coverage=.5,
        spline_knot_count=6, ridge_alpha=1.,
    )
    with tempfile.TemporaryDirectory(dir=directory) as seed_dir:
        seed, _, _, _ = run_arm(Path(seed_dir) / "seed", predictors, responses, reference, aoi, config)
    retained = (seed.fitted, config)
    all_names = tuple(band.name for band in responses)
    same_names_new_values = [*responses[:-1], RasterBand(all_names[-1], responses[0].path)]
    cases = [
        ("drop", predictors, responses[:-1], set(all_names[:-1])),
        ("restore", predictors, responses, set(all_names)),
        ("change_observations", predictors, same_names_new_values, set(all_names[:-1])),
        ("expand_footprint", predictors, [*responses, extended], set()),
        ("drop_predictor", predictors[1:], responses, set()),
    ]
    print(f"{size}x{size} at 500 m; {len(seed.fitted.prepared_data.table)} seed rows; "
          f"retained full fitted snapshot {len(pickle.dumps(retained, protocol=5)) / 2**20:.2f} MiB",
          flush=True)
    print("trial,selection,arm,rows,hits,solves,sample_s,screen_s,fit_s,calibrate_s,maps_s,total_s", flush=True)
    measures = defaultdict(list)
    for trial in range(repeats):
        for label, selected_predictors, selected_responses, expected_hits in cases:
            with tempfile.TemporaryDirectory(dir=directory) as tmp:
                pair = {}
                arms = ("fresh", "reuse") if trial % 2 == 0 else ("reuse", "fresh")
                for arm in arms:
                    run, hits, solves, times = run_arm(
                        Path(tmp) / arm, selected_predictors, selected_responses, reference, aoi,
                        config, retained if arm == "reuse" else None,
                    )
                    assert hits == (expected_hits if arm == "reuse" else set()), (label, hits)
                    selected_names = tuple(b.name for b in selected_responses)
                    assert tuple(run.fitted.responses) == selected_names
                    assert solves == {n: config.fold_count + 1 for n in selected_names if n not in hits}
                    keys = ["row", "column", "area_weight_m2", "spatial_fold"]
                    rows = run.fitted.prepared_data.table
                    initial = seed.fitted.prepared_data.table
                    assert rows[keys].equals(initial[keys]) == (label != "expand_footprint")
                    if label == "expand_footprint":
                        assert rows.area_weight_m2.sum() > initial.area_weight_m2.sum()
                    pair[arm] = run
                    durations = [times[s] for s in ("sample", "screen", "fit", "calibrate", "maps", "total")]
                    print(f"{trial + 1},{label},{arm},{len(rows)},{len(hits)},{sum(solves.values())},"
                          + ",".join(f"{sec:.4f}" for sec in durations), flush=True)
                    measures[label, arm].append(durations)
                verify_outputs(pair["fresh"], pair["reuse"])
    print("median,selection,arm,sample_s,screen_s,fit_s,calibrate_s,maps_s,total_s")
    for (label, arm), trials in measures.items():
        medians = [statistics.median(values) for values in zip(*trials)]
        print(f"median,{label},{arm}," + ",".join(f"{s:.4f}" for s in medians))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=760, help="Square grid width in 500 m cells (at least 64)")
    parser.add_argument("--repeats", type=int, default=2, help="Paired trials, alternating execution order")
    parser.add_argument("--reference-vector", type=Path, help="Optional Wisconsin reference polygons with CRS")
    args = parser.parse_args()
    if args.size < 64 or args.repeats < 1:
        parser.error("size must be at least 64 and repeats must be positive")
    print(f"{platform.platform()}, Python {platform.python_version()}, NumPy {np.__version__}, "
          f"pandas {pd.__version__}, scikit-learn {sklearn.__version__}, Rasterio {rasterio.__version__}",
          flush=True)
    with tempfile.TemporaryDirectory() as temporary, threadpool_limits(limits=1):
        benchmark(Path(temporary), args.size, args.repeats, args.reference_vector)
