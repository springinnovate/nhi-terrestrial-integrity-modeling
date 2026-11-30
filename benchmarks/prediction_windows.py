"""Compare single- and two-worker prepared-raster prediction on a 500 m grid.

Run from a checkout with python -m benchmarks.prediction_windows --cpus 8 10.
Choose logical CPUs belonging to different physical cores. psutil is used only
by the benchmark. An optional reference vector replaces the generated mask.
"""

from __future__ import annotations

import argparse
from dataclasses import fields
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

import numpy as np
import psutil
from pyproj import Transformer
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from shapely.geometry import box
from threadpoolctl import threadpool_limits

from scripts import prepared_runner
from scripts.habitat_training import IntegrityConfiguration
from scripts.prepared_rasters import RasterBand


PREDICTORS = [f"p{i:02d}" for i in range(1, 20)] + ["landform"]
RESPONSES = [f"r{i:02d}" for i in range(1, 19)]
WINDOW_SIZE = 256


def grid(size):
    """Match the Wisconsin-sized grid and keep a polygon hole in the output crop."""
    x, y = Transformer.from_crs(4326, 6933, always_xy=True).transform(-89.8, 44.6)
    left = round((x - size * 250) / 64000) * 64000
    top = round((y + size * 250) / 64000) * 64000
    extent = size * 500
    aoi = box(left + 10, top - extent + 10, left + extent - 10, top - 10)
    hole = box(left + .3 * extent, top - .5 * extent, left + .4 * extent, top - .45 * extent)
    return from_origin(left, top, 500, 500), aoi.difference(hole)


def create_inputs(path, size, reference_vector):
    transform, _ = grid(size)
    profile = dict(driver="GTiff", height=size, width=size, count=1, crs="EPSG:6933",
                   transform=transform, tiled=True, blockxsize=128, blockysize=128)
    row, col = np.indices((size, size))
    rng = np.random.default_rng(86)
    for i, name in enumerate(PREDICTORS + RESPONSES):
        if name == "landform":
            data = ((col // 11 + row // 17) % 5).astype("float32")
        else:
            data = (.1 * i + np.sin((col + i * 10) / (30 + i)) + np.cos((row - i * 4) / (21 + i))
                    + .15 * rng.normal(size=row.shape)).astype("float32")
        gap = min(128, size // 5)
        data[gap:2 * gap, 2 * gap:3 * gap] = -9999
        data[2, 3] = 0
        with rasterio.open(path / f"{name}.tif", "w", dtype="float32", nodata=-9999, **profile) as ds:
            ds.write(data, 1)
    if reference_vector:
        import pyogrio

        geoms = pyogrio.read_dataframe(reference_vector, columns=[]).to_crs(6933).geometry.dropna()
        reference = rasterize(geoms, out_shape=row.shape, transform=transform, default_value=1, dtype="uint8")
    else:
        reference = ((row // 7 + 3 * (col // 9)) % 13 == 0).astype("uint8")
    assessment = ((row + col) % 29 != 0).astype("uint8")
    for name, mask in (("reference", reference), ("assessment", assessment)):
        with rasterio.open(path / f"{name}.tif", "w", dtype="uint8", **profile) as ds:
            ds.write(mask, 1)


def verified_hashes(run):
    """Hash all reopened native pixels, masks and descriptive metadata."""
    hashes = {}
    for field in fields(run):
        if field.name == "fitted":
            continue
        digest = hashlib.sha256()
        with rasterio.open(getattr(run, field.name)) as ds:
            details = (ds.crs.to_wkt(), tuple(ds.transform), ds.shape, ds.dtypes, ds.nodatavals,
                       ds.block_shapes, ds.descriptions, ds.tags(), [ds.tags(i) for i in ds.indexes])
            digest.update(json.dumps(details, sort_keys=True).encode())
            for _, window in ds.block_windows(1):
                digest.update(ds.read(window=window).tobytes())
                digest.update(ds.read_masks(window=window).tobytes())
        hashes[field.name] = digest.hexdigest()
    return hashes


def peak_mib():
    if sys.platform == "win32":
        return psutil.Process().memory_info().peak_wset / 2**20
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)


def trial(path, output, size, case, workers):
    selected = PREDICTORS if case == "full" else PREDICTORS[:4] + ["landform"]
    responses = RESPONSES if case == "full" else RESPONSES[:2]
    inputs = [RasterBand(n, path / f"{n}.tif") for n in selected + responses]
    reference, assessment = (RasterBand(n, path / f"{n}.tif") for n in ("reference", "assessment"))
    block = min(25000, max(2000, size * 500 // 12))
    config = IntegrityConfiguration(fold_count=5, sampling_block_size_meters=block,
                                    validation_block_size_meters=2 * block, minimum_predictor_coverage=.8,
                                    maximum_row_missing_fraction=.2, minimum_response_coverage=.5,
                                    spline_knot_count=6, ridge_alpha=1.)
    _, aoi = grid(size)
    times = {}

    def progress(phase, completed, total):
        if phase == "Predicting raster windows" and completed in (0, 1):
            times[completed] = time.perf_counter()

    start = time.perf_counter()
    result = prepared_runner.run_habitat_condition(
        inputs[:len(selected)], inputs[len(selected):], reference, aoi, output, config,
        categorical_predictor_name="landform", samples_per_class_per_block=100, random_seed=42,
        tile_size_pixels=128, window_size_pixels=WINDOW_SIZE, covariance_shrinkage=.1,
        assessment_mask=assessment, progress=progress, prediction_workers=workers,
    )
    finish = time.perf_counter()
    memory = peak_mib()  # Take this before checking rasters or loading in-memory replay inputs.
    hashes = verified_hashes(result)
    calibration = prepared_runner.CalibratedHabitatFit.from_fitted(result.fitted)
    if calibration.predictor_names != tuple(selected) or calibration.response_names != tuple(responses):
        raise RuntimeError("The benchmark fit screened out a required input.")

    # Capture the writer's actual numerical jobs so its AOI, masks, band order
    # and edge windows also govern the compute-only measurement.
    jobs = []

    def collect(windows, workers):
        for window, calculate in windows:
            jobs.append((window, calculate))
            yield window, None

    with tempfile.TemporaryDirectory(dir=output.parent) as replay:
        with patch.object(prepared_runner, "_predict_windows", collect):
            prepared_runner.apply_habitat_condition(
                calibration, inputs[:len(selected)], inputs[len(selected):], reference, aoi,
                Path(replay) / "maps", window_size_pixels=WINDOW_SIZE, assessment_mask=assessment,
            )
    kernel_start = time.perf_counter()
    for _ in prepared_runner._predict_windows(iter(jobs), workers):
        pass
    return dict(wall=finish - start, maps=finish - times[0], first=times[1] - times[0],
                kernel=time.perf_counter() - kernel_start, peak_mib=memory, hashes=hashes)


def benchmark(args):
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary)
        create_inputs(path, args.size, args.reference_vector)
        for case in ("full", "small"):
            baseline = None
            samples = {1: [], 2: []}
            for pair in range(args.repeats):
                for workers in ((1, 2) if pair % 2 == 0 else (2, 1)):
                    with tempfile.TemporaryDirectory(dir=path) as dest:
                        command = [sys.executable, "-B", "-m", "benchmarks.prediction_windows",
                                   "--cpus", *map(str, args.cpus), "--size", str(args.size),
                                   "--trial", str(path), str(Path(dest) / "maps"), case, str(workers)]
                        result = subprocess.check_output(command, env={
                            **os.environ, "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                            "OMP_NUM_THREADS": "1", "GDAL_NUM_THREADS": "1",
                        }, text=True)
                        values = json.loads(result)
                        hashes = values.pop("hashes")
                        if baseline is None:
                            baseline = hashes
                        if hashes != baseline or len(hashes) != 5:
                            raise RuntimeError(f"Output mismatch for {case}, pair {pair + 1}, {workers} workers.")
                        samples[workers].append(values)
                        print(case, pair + 1, workers, json.dumps(values), flush=True)
            for workers, runs in samples.items():
                print("MEDIAN", case, workers,
                      json.dumps({key: statistics.median(run[key] for run in runs) for key in runs[0]}),
                      flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpus", required=True, type=int, nargs=2, help="Logical CPU IDs on separate physical cores")
    parser.add_argument("--size", type=int, default=760)
    parser.add_argument("--reference-vector", type=Path, help="Optional Wisconsin reference polygons with a CRS")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--trial", nargs=4, help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.size < 64 or options.repeats < 1 or len(set(options.cpus)) != 2:
        parser.error("size must be at least 64, repeats positive and CPU IDs distinct")
    psutil.Process().cpu_affinity(options.cpus)
    with threadpool_limits(limits=1):
        if options.trial:
            source, dest, workload, count = options.trial
            print(json.dumps(trial(Path(source), Path(dest), options.size, workload, int(count))))
        else:
            print(platform.platform(), sys.version, rasterio.__version__, np.__version__,
                  "CPUs", psutil.Process().cpu_affinity(), flush=True)
            benchmark(options)
