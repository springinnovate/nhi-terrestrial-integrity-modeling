"""Run Habitat condition from real prepared rasters through written GeoTIFFs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import fields, replace
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import rasterio
from rasterio import Affine
from rasterio.features import geometry_mask
from shapely.affinity import affine_transform
from shapely.geometry import box, mapping

from scripts import habitat_condition, prepared_runner
from scripts.habitat_training import IntegrityConfiguration
from scripts.prepared_rasters import PreparedRasterReader, RasterBand
from scripts.prepared_runner import HabitatConditionRun, run_habitat_condition


class PreparedRunnerTests(unittest.TestCase):
    """Check model wiring, masks, output placement and run-owned cleanup."""

    def setUp(self) -> None:
        """Write a small reference/background stack with controlled data gaps."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.grid = Affine(1000, 0, -6000, 0, -1000, 12000)
        rows, columns = np.indices((24, 24))
        temperature = rows * 0.3 + columns * 0.07
        category = (rows + columns) % 3
        self.reference = (rows < 5).astype(float)
        canopy = 1 + 0.3 * temperature + 0.1 * category + 0.04 * np.sin(rows + columns)
        productivity = 2 + 0.2 * temperature - 0.15 * category + 0.03 * np.cos(rows * 2 + columns)
        canopy += 0.15 * (columns % 3) * (1 - self.reference)
        productivity += 0.1 * (rows % 3) * (1 - self.reference)
        self.values = np.stack((canopy, category, productivity, temperature, self.reference))
        self.values[1, 6, 2] = -9999
        self.values[[1, 3], 6, 3] = -9999
        self.values[0, 6, 8] = -9999
        self.data_path = self.write_raster("inputs.tif", self.values)
        self.reference_band = RasterBand("reference", self.data_path, 5)
        self.assessment = (rows >= 5).astype(float)
        self.assessment[6, 4:8] = [0, 2, np.nan, -9999]
        assessment_path = self.write_raster("assessment.tif", self.assessment[None])
        self.assessment_band = RasterBand("assessment", assessment_path)
        self.predictors = (
            RasterBand("category", self.data_path, 2),
            RasterBand("temperature", self.data_path, 4),
        )
        self.responses = (
            RasterBand("productivity", self.data_path, 3),
            RasterBand("canopy", self.data_path),
        )
        pixels = (box(1.1, 1.1, 22.9, 10.9)
                  .difference(box(1.1, 1.1, 3.9, 3.9))
                  .difference(box(10.1, 7.1, 12.9, 8.9)))
        to_grid = [1000, 0, 0, -1000, -6000, 12000]
        self.aoi = affine_transform(pixels, to_grid)
        # After the crop at column 1, this gap occupies a full 5-pixel window.
        self.split_aoi = affine_transform(pixels.difference(box(16, 0, 21, 24)), to_grid)
        self.configuration = IntegrityConfiguration(
            fold_count=3, sampling_block_size_meters=2000,
            validation_block_size_meters=4000, minimum_predictor_coverage=0.8,
            maximum_row_missing_fraction=0.5, minimum_response_coverage=0.5,
            spline_knot_count=3, ridge_alpha=1.0,
        )

    def write_raster(self, filename: str, values: np.ndarray) -> Path:
        """Write aligned fixture bands with -9999 as NoData.

        Args:
            filename: Filename within the test directory.
            values: Band, row and column values.

        Returns:
            Path to the GeoTIFF.
        """
        path = self.directory / filename
        with rasterio.open(
            path, "w", driver="GTiff", count=len(values),
            width=values.shape[2], height=values.shape[1],
            dtype="float64", crs="EPSG:6933", transform=self.grid, nodata=-9999,
        ) as destination:
            destination.write(values)
        return path

    def run_model(
        self, name: str, assessment: RasterBand | None = None,
        progress: Callable[[str, int, int], None] | None = None,
        categorical_predictor: str | None = "category",
        *, output_compression_threads: int | None = None, prediction_workers: int | None = None,
        prediction_aoi_mask: RasterBand | None = None,
    ) -> HabitatConditionRun:
        """Calculate this fixture into a new directory.

        Args:
            name: Output directory name within the test directory.
            assessment: Optional mask limiting predictions.
            progress: Optional supervising callback.
            categorical_predictor: Use the category band, or omit it for a continuous-only fit.
            output_compression_threads: Explicit writer budget, or None to test the default.
            prediction_workers: Explicit numerical worker budget, or None to test the default.
            prediction_aoi_mask: Optional aligned membership raster to use for prediction.

        Returns:
            Completed run and its output paths.
        """
        options = (
            {} if output_compression_threads is None
            else {"output_compression_threads": output_compression_threads}
        )
        if prediction_aoi_mask is not None:
            options["prediction_aoi_mask"] = prediction_aoi_mask
        if prediction_workers is not None:
            options["prediction_workers"] = prediction_workers
        return run_habitat_condition(
            self.predictors if categorical_predictor else self.predictors[1:],
            self.responses, self.reference_band, self.aoi,
            self.directory / name, self.configuration,
            categorical_predictor_name=categorical_predictor, samples_per_class_per_block=100,
            random_seed=17, tile_size_pixels=8, window_size_pixels=5,
            covariance_shrinkage=0.1, assessment_mask=assessment, progress=progress,
            **options,
        )

    def test_continuous_only_similarity_outside_reference_sites(self) -> None:
        """Score background pixels using temperature alone and retain the reference mask."""
        run = self.run_model("continuous", categorical_predictor=None)
        self.assertEqual(("temperature",), run.fitted.predictor_names)
        with rasterio.open(run.reference_similarity) as source:
            similarity = source.read(1, masked=True)
        self.assertTrue(similarity.mask[self.reference[1:11, 1:23] == 1].all())
        scores = similarity.compressed()
        self.assertGreater(scores.size, 0)
        self.assertTrue(((scores >= 0) & (scores <= 1)).all())
        self.assertGreater(np.ptp(scores), 0)

    def test_writes_similarity_and_diagnostics_with_both_mask_choices(self) -> None:
        """Match CLI window calculations while writing an AOI-aligned crop."""
        from rasterio.coords import BoundingBox
        from rasterio.crs import CRS
        from scripts.apply_reference_condition_models import (
            InferenceOutputGrid, ReferenceDepartureCalibration, ResponseModel,
            calculate_inference_tile,
        )
        from scripts.raster_cache_utils import CachedRasterTile, CacheTile

        previous_sample = None
        cases = (
            ("default", None, self.aoi),
            ("assessment", self.assessment_band, self.aoi),
            ("split", self.assessment_band, self.split_aoi),
        )
        for case, assessment, aoi in cases:
            with self.subTest(case=case), patch.object(self, "aoi", aoi):
                events: list[tuple[str, int, int]] = []

                def report(phase: str, completed: int, total: int) -> None:
                    """Record progress for this run.

                    Args:
                        phase: Current calculation phase.
                        completed: Completed steps in the phase.
                        total: Steps in the phase.
                    """
                    events.append((phase, completed, total))

                prediction_reads = []
                original_read = PreparedRasterReader.read_window

                def record_read(reader, window, *args, **kwargs):
                    if events and events[-1][0] == "Predicting raster windows":
                        prediction_reads.append((window.row_off - 1, window.col_off - 1))
                    return original_read(reader, window, *args, **kwargs)

                with (
                    patch.object(PreparedRasterReader, "read_window", record_read),
                    patch("scripts.prepared_runner.predict_raster_window",
                          wraps=habitat_condition.predict_raster_window) as kernel,
                ):
                    run = self.run_model(f"output-{case}", assessment, report)
                fitted = run.fitted
                self.assertEqual(("temperature", "category"), fitted.predictor_names)
                self.assertEqual(("productivity", "canopy"), tuple(fitted.responses))
                if case == "assessment":
                    pd.testing.assert_frame_equal(fitted.prepared_data.table, previous_sample)
                previous_sample = fitted.prepared_data.table
                crop_transform = self.grid * Affine.translation(1, 1)
                inside = geometry_mask(
                    [mapping(self.aoi)], out_shape=(10, 22),
                    transform=crop_transform, invert=True,
                )
                expected_reads = [
                    (row, column) for row in range(0, 10, 5) for column in range(0, 22, 5)
                    if inside[row:row + 5, column:column + 5].any()
                ]
                self.assertEqual(prediction_reads, expected_reads)
                self.assertEqual(kernel.call_count, len(expected_reads))
                response_names = tuple(fitted.responses)
                models = tuple(ResponseModel(
                    self.directory / "unused-model.joblib", name, name, name,
                    fitted.predictor_names, response.overall_metrics["weighted_rmse"], response.model,
                ) for name, response in fitted.responses.items())
                reference_rows = fitted.prepared_data.table["reference_site"].eq(1).to_numpy()
                complete = reference_rows & np.isfinite(np.column_stack([
                    response.standardized_departure for response in fitted.responses.values()
                ])).all(axis=1)
                weights = fitted.prepared_data.table["area_weight_m2"].to_numpy()
                calibration = ReferenceDepartureCalibration(
                    fitted.reference_distribution, self.directory / "unused-predictions.parquet",
                    response_names, 0.1, int(reference_rows.sum()), int(complete.sum()),
                    float(weights[reference_rows].sum()), float(weights[complete].sum()),
                    fitted.environmental_applicability,
                )
                calculated = calculate_inference_tile(
                    CachedRasterTile(
                        CacheTile(0, 0, "x+000000_y+000000", -6000, -12000, 18000, 12000),
                        self.data_path, self.data_path.stat().st_size, "",
                    ), None if assessment is None else assessment.path, 5, self.aoi,
                    InferenceOutputGrid(
                        CRS.from_epsg(6933), crop_transform,
                        BoundingBox(-5000, 1000, 17000, 11000), 22, 10, 1000,
                    ), (4, 2, 3, 1, 5), fitted.predictor_names, models, calibration, 0.5, 4,
                )
                arrays = {}
                for field in fields(calculated.windows[0].prediction):
                    first = getattr(calculated.windows[0].prediction, field.name)
                    arrays[field.name] = np.empty((*first.shape[:-2], 10, 22), dtype=first.dtype)
                for computed in calculated.windows:
                    slices = computed.destination_window.toslices()
                    for name, values in arrays.items():
                        values[(..., *slices)] = getattr(computed.prediction, name)
                prediction = habitat_condition.RasterWindowPrediction(**arrays)
                similarity = np.where(
                    prediction.departure_percentile == habitat_condition.FLOAT_NODATA,
                    habitat_condition.FLOAT_NODATA, 1 - prediction.departure_percentile,
                )
                for path, expected, descriptions, nodata in (
                    (run.reference_similarity, similarity[None], ("Reference similarity score",), -9999),
                    (run.environmental_distance, prediction.environmental_distance,
                     ("Predictor distance to nearest reference (in standard deviations)",), -9999),
                    (run.expected_reference, prediction.expected_reference, response_names, -9999),
                    (run.observed_minus_expected, prediction.observed_minus_expected, response_names, -9999),
                    (run.standardized_deviation, prediction.standardized_deviation, response_names, -9999),
                    (run.inference_status, prediction.inference_status,
                     ("Prediction status", "Missing predictor count"), 255),
                ):
                    with rasterio.open(path) as source:
                        self.assertEqual(source.crs.to_epsg(), 6933)
                        self.assertEqual(source.transform, crop_transform)
                        self.assertEqual(source.shape, (10, 22))
                        self.assertEqual(source.descriptions, descriptions)
                        self.assertEqual(source.nodata, nodata)
                        actual = source.read()
                        np.testing.assert_array_equal(source.read_masks() != 0, expected != nodata)
                    self.assertEqual(actual.dtype, expected.dtype)
                    np.testing.assert_array_equal(actual, expected)
                valid = similarity != -9999
                self.assertGreater(np.count_nonzero(valid), 0)
                self.assertTrue(np.all((similarity[valid] >= 0) & (similarity[valid] <= 1)))
                self.assertTrue(np.all(similarity[self.reference[1:11, 1:23] == 1] == -9999))
                self.assertTrue(np.all(similarity[~inside] == -9999))
                self.assertEqual(similarity[5, 7], -9999)
                self.assertEqual(
                    [event for event in events if event[0] == "Predicting raster windows"],
                    [("Predicting raster windows", count, 10) for count in range(11)],
                )

    def test_alternative_families_scale_raster_errors_by_held_out_reference_rmse(self) -> None:
        """Check estimator selection and pixel departures against the held-out errors."""
        for family, estimator in (
            ("lasso", "Lasso"), ("random_forest", "RandomForestRegressor"),
            ("xgboost", "XGBRegressor"),
        ):
            with self.subTest(family=family):
                self.configuration = replace(self.configuration, family=family)
                run = self.run_model(family)
                table = run.fitted.prepared_data.table
                with (
                    rasterio.open(run.observed_minus_expected) as raw,
                    rasterio.open(run.standardized_deviation) as standardized,
                    rasterio.open(run.reference_similarity) as similarity,
                ):
                    scores = similarity.read(1, masked=True).compressed()
                    self.assertGreater(scores.size, 0)
                    self.assertTrue(np.all((scores >= 0) & (scores <= 1)))
                    for band, (name, response) in enumerate(run.fitted.responses.items(), 1):
                        self.assertEqual(type(response.model["regressor"]).__name__, estimator)
                        errors = table[name] - response.out_of_fold_expected
                        reference = table["reference_site"].eq(1) & np.isfinite(errors)
                        rmse = np.sqrt(np.average(
                            errors[reference] ** 2, weights=table.loc[reference, "area_weight_m2"],
                        ))
                        np.testing.assert_allclose(
                            standardized.read(band, masked=True).compressed(),
                            raw.read(band, masked=True).compressed() / rmse, rtol=1e-6,
                        )

    def test_reads_only_the_bands_and_masks_each_stage_uses(self) -> None:
        """Keep pixels made eligible by screened responses and trace actual band reads."""
        from rasterio.vrt import WarpedVRT
        from scripts import prepared_rasters

        rare_response = np.full_like(self.reference, -9999)
        rare_response[8, 17] = 23
        self.values[:4, 8, 17:19] = -9999
        rare_predictor = np.full_like(self.reference, -9999)
        path = self.write_raster("selected.tif", np.vstack((
            self.values, rare_predictor[None], rare_response[None],
        )))
        self.predictors = (
            RasterBand("category", path, 2), RasterBand("temperature", path, 4),
            RasterBand("rare_predictor", path, 6),
        )
        self.responses = (
            RasterBand("productivity", path, 3), RasterBand("canopy", path, 1),
            RasterBand("rare_response", path, 7),
        )
        self.reference_band = RasterBand("reference", path, 5)
        phase = None
        reads = {}
        original_read = prepared_rasters._read_band_values

        def progress(stage, completed, total):
            nonlocal phase
            phase = stage

        def record_read(source, index, window):
            band = "assessment" if isinstance(source, WarpedVRT) else index
            reads.setdefault(phase, {}).setdefault(window, []).append(band)
            return original_read(source, index, window)

        assessment = self.assessment.copy()
        assessment[1:6, 1:6] = 0
        assessment[1:4, 1:4] = 1  # Only the polygon hole is selected in this window.
        assessment[:, 21:] = 0  # Also exclude both partial-width edge windows.
        mask = RasterBand("assessment", self.write_raster("sparse.tif", assessment[None]))
        with patch.object(prepared_rasters, "_read_band_values", record_read):
            run = self.run_model("stage-reads", mask, progress, prediction_workers=2)

        self.assertEqual(run.fitted.predictor_names, ("temperature", "category"))
        self.assertEqual(tuple(run.fitted.responses), ("productivity", "canopy"))
        sample = run.fitted.prepared_data.table.set_index(["row", "column"])
        # The cap exceeds each stratum's population. Every eligible pixel represents itself.
        inside = geometry_mask(
            [mapping(self.aoi)], out_shape=self.reference.shape, transform=self.grid, invert=True,
        )
        eligible = (self.values[:4] != -9999).any(axis=0) | (rare_response != -9999)
        self.assertEqual(set(sample.index), set(zip(*np.nonzero(inside & eligible))))
        self.assertTrue(sample["area_weight_m2"].eq(abs(self.grid.determinant)).all())
        self.assertEqual(sample.loc[(8, 17), "rare_response"], 23)
        self.assertTrue(sample.loc[(8, 17), ["category", "canopy"]].isna().all())
        selected = [2, 4, 6, 3, 1, 7]
        selection = reads["Selecting sample pixels"]
        for bands in selection.values():
            self.assertNotIn("assessment", bands)
            self.assertEqual(bands[-1], 5)
            self.assertEqual(bands[:-1], selected[:len(bands) - 1])
        self.assertIn([2, 5], selection.values())
        marker = next(window for window in selection if
                      window.row_off <= 8 < window.row_off + window.height and
                      window.col_off <= 17 < window.col_off + window.width)
        self.assertEqual(selection[marker], selected + [5])
        for bands in reads["Reading sample values"].values():
            self.assertEqual(bands, selected)
        predictions = reads["Predicting raster windows"]
        self.assertTrue(any(window.width < 5 or window.height < 5 for window in predictions))
        excluded = [window for window, bands in predictions.items() if bands == ["assessment"]]
        self.assertEqual([(w.row_off, w.col_off) for w in excluded], [(1, 1), (1, 21), (6, 21)])
        for window, bands in predictions.items():
            if window not in excluded:
                self.assertEqual(bands, ["assessment", 4, 2, 3, 1, 5])
        with rasterio.open(run.inference_status) as status:
            codes, counts = status.read()
            area = inside[1:11, 1:23]
            target = area & (assessment[1:11, 1:23] == 1)
            np.testing.assert_array_equal(codes == 255, ~area)
            np.testing.assert_array_equal(codes == 0, area & ~target)
            np.testing.assert_array_equal(counts == 255, ~target)

    def test_wide_stack_writes_distinct_missing_counts_and_masks(self) -> None:
        """Reopen sparse and fully observed pixels in a 257-predictor run."""
        values = np.repeat(self.values[3:4], 257, axis=0)
        for column, missing in zip((9, 10, 11), (254, 255, 256), strict=True):
            values[:missing, 6, column] = -9999
        path = self.write_raster("wide.tif", values)
        predictors = tuple(RasterBand(f"predictor_{i}", path, i + 1) for i in range(257))
        run = run_habitat_condition(
            predictors, self.responses, self.reference_band, self.aoi,
            self.directory / "wide", replace(self.configuration, maximum_row_missing_fraction=.2),
            samples_per_class_per_block=100, random_seed=17, tile_size_pixels=24,
            window_size_pixels=24, covariance_shrinkage=.1, assessment_mask=self.assessment_band,
        )
        self.assertEqual(len(run.fitted.predictor_names), 257)
        # Three sparse pixels, a fully observed pixel and one outside assessment.
        locations = [self.grid * (column + .5, 6.5) for column in (9, 10, 11, 12, 4)]
        with rasterio.open(run.reference_similarity) as source:
            scores = np.ma.vstack(list(source.sample(locations, masked=True)))
            self.assertEqual(
                np.ma.getmaskarray(scores)[:, 0].tolist(), [True, True, True, False, True]
            )
        with rasterio.open(run.inference_status) as source:
            diagnostics = np.ma.vstack(list(source.sample(locations, masked=True)))
            self.assertEqual(diagnostics[:, 0].tolist(), [1, 1, 1, 2, 0])
            self.assertEqual(diagnostics[:, 1].tolist(), [254, 255, 256, 0, None])
            self.assertEqual(source.dtypes, ("uint16", "uint16"))
            self.assertEqual(source.nodata, 65535)
            self.assertEqual(source.tags()["status_65535"], "outside AOI")

    def test_bounds_compression_for_all_complete_lossless_outputs(self) -> None:
        """Respect each run's CPU budget and reopen equivalent masked, ordered TIFFs."""

        results = []
        for requested in (None, 2):
            with (
                rasterio.Env(GDAL_NUM_THREADS="4"),
                patch.object(
                    rasterio,
                    "open",
                    wraps=rasterio.open,
                ) as opened,
            ):
                result = self.run_model(
                    f"compression-{requested}",
                    self.assessment_band,
                    output_compression_threads=requested,
                )
            writers = [
                call for call in opened.call_args_list if call.args[1:2] == ("w",)
            ]
            self.assertEqual(
                [call.kwargs.get("NUM_THREADS") for call in writers],
                [str(requested or 1)] * 6,
            )
            results.append(result)

        self.assert_same_maps(*results)

        for unsupported in (0, 3):
            with (
                self.subTest(unsupported=unsupported),
                self.assertRaisesRegex(
                    ValueError,
                    "compression.*1 or 2",
                ),
            ):
                self.run_model("unsupported", output_compression_threads=unsupported)
            self.assertFalse((self.directory / "unsupported").exists())

    def test_cancellation_removes_partial_outputs_and_closes_files(self) -> None:
        """Cancel after writing, preserve unrelated files, and allow a fresh run."""
        marker = self.directory / "unrelated.txt"
        marker.write_text("keep", encoding="utf-8")

        def cancel(phase: str, completed: int, total: int) -> None:
            """Cancel after the requested prediction window is reported.

            Args:
                phase: Current calculation phase.
                completed: Completed steps in the phase.
                total: Steps in the phase.

            Raises:
                InterruptedError: On the requested completed window.
            """
            if phase == "Predicting raster windows" and completed == cancel_after:
                raise InterruptedError("cancel this run")

        for threads, cancel_after, aoi in (
            (None, 1, self.aoi), (2, 1, self.aoi), (None, 4, self.split_aoi),
        ):
            with (
                self.subTest(threads=threads, window=cancel_after),
                patch.object(self, "aoi", aoi),
                self.assertRaisesRegex(InterruptedError, "cancel this run"),
            ):
                self.run_model(
                    "cancelled", progress=cancel, output_compression_threads=threads
                )
            self.assertFalse((self.directory / "cancelled").exists())
        self.assertEqual(marker.read_text(encoding="utf-8"), "keep")
        with rasterio.open(self.data_path) as source:
            np.testing.assert_array_equal(source.read(), self.values)
        rerun = self.run_model("cancelled")
        with rasterio.open(rerun.reference_similarity) as source:
            self.assertGreater(source.read(1, masked=True).count(), 0)
        calibration = prepared_runner.CalibratedHabitatFit.from_fitted(rerun.fitted)
        with self.assertRaisesRegex(InterruptedError, "cancel this run"):
            prepared_runner.apply_habitat_condition(
                calibration, self.predictors, self.responses, self.reference_band,
                self.aoi, self.directory / "cancelled-apply", window_size_pixels=5,
                assessment_mask=self.assessment_band, progress=cancel,
            )
        self.assertFalse((self.directory / "cancelled-apply").exists())
        self.assertTrue(rerun.reference_similarity.exists())

    def assert_same_maps(
        self, first_run: HabitatConditionRun,
        second_run: HabitatConditionRun | prepared_runner.HabitatConditionMaps,
    ) -> None:
        """Compare the rasters' grids, semantics, masks and all stored values."""
        for name in (
            "reference_similarity", "expected_reference", "observed_minus_expected",
            "standardized_deviation", "inference_status", "environmental_distance",
        ):
            with (
                self.subTest(output=name),
                rasterio.open(getattr(first_run, name)) as first,
                rasterio.open(getattr(second_run, name)) as second,
            ):
                self.assertEqual(first.profile, second.profile)
                self.assertEqual(first.descriptions, second.descriptions)
                self.assertEqual(first.tags(), second.tags())
                np.testing.assert_array_equal(first.read(), second.read())
                np.testing.assert_array_equal(first.read_masks(), second.read_masks())

    def test_prediction_reads_aligned_area_mask_for_fit_and_application(self) -> None:
        """Match every output for cropped, disconnected areas without rasterizing prediction windows."""
        self.aoi = self.split_aoi
        baseline = self.run_model("vector", self.assessment_band)
        membership = geometry_mask([mapping(self.aoi)], (24, 24), self.grid, invert=True)
        area_band = RasterBand("area", self.write_raster("area.tif", membership[None]))
        with patch("scripts.prepared_runner.geometry_mask", side_effect=AssertionError("area already rasterized")):
            fitted = self.run_model("raster", self.assessment_band, prediction_aoi_mask=area_band)
            applied = prepared_runner.apply_habitat_condition(
                prepared_runner.CalibratedHabitatFit.from_fitted(baseline.fitted),
                self.predictors, self.responses, self.reference_band, self.aoi,
                self.directory / "calibrated", window_size_pixels=5,
                assessment_mask=self.assessment_band, prediction_aoi_mask=area_band,
            )
        self.assert_same_maps(baseline, fitted)
        self.assert_same_maps(baseline, applied)

    def test_reuses_calibration_for_smaller_and_larger_masks(self) -> None:
        """Apply one screened fit with smaller, larger and empty masks against fresh runs."""
        screened = self.write_raster("screened.tif", np.stack((
            np.full_like(self.reference, -9999), np.ones_like(self.reference),
        )))
        self.predictors += (RasterBand("missing", screened, 1),)
        self.responses += (RasterBand("constant", screened, 2),)
        original = self.run_model("original", self.assessment_band)
        calibration = prepared_runner.CalibratedHabitatFit.from_fitted(original.fitted)
        with self.assertRaisesRegex(ValueError, "differs from the fitted setting"):
            prepared_runner.CalibratedHabitatFit.from_fitted(
                original.fitted, maximum_predictor_missing_fraction=0.25,
            )
        older_fit = replace(original.fitted, maximum_predictor_missing_fraction=None)
        with self.assertRaisesRegex(ValueError, "original missing-predictor cutoff"):
            prepared_runner.CalibratedHabitatFit.from_fitted(older_fit)
        restored = prepared_runner.CalibratedHabitatFit.from_fitted(
            older_fit, maximum_predictor_missing_fraction=self.configuration.maximum_row_missing_fraction,
        )
        self.assertEqual(
            restored.maximum_predictor_missing_fraction, calibration.maximum_predictor_missing_fraction,
        )
        self.assertEqual(calibration.predictor_names, ("temperature", "category"))
        self.assertEqual(calibration.response_names, ("productivity", "canopy"))
        smaller = self.assessment.copy()
        smaller[:, 12:] = 0
        masks = (smaller, np.ones_like(self.reference), np.zeros_like(self.reference))
        valid_scores = []
        for number, values in enumerate(masks):
            mask = RasterBand("assessment", self.write_raster(f"mask-{number}.tif", values[None]))
            fresh = self.run_model(f"fresh-{number}", mask)
            events = []
            with (
                patch.object(prepared_runner, "sample_prepared_rasters", side_effect=AssertionError("sampled")),
                patch.object(prepared_runner, "fit_habitat_condition", side_effect=AssertionError("refitted")),
            ):
                applied = prepared_runner.apply_habitat_condition(
                    calibration, self.predictors, self.responses, self.reference_band,
                    self.aoi, self.directory / f"applied-{number}", window_size_pixels=5,
                    assessment_mask=mask, progress=lambda *event: events.append(event),
                )
            self.assert_same_maps(fresh, applied)
            self.assertEqual(events, [("Predicting raster windows", i, 10) for i in range(11)])
            with rasterio.open(applied.reference_similarity) as src:
                valid_scores.append(src.read_masks(1) != 0)
            if not values.any():
                with rasterio.open(applied.inference_status) as status:
                    codes, counts = status.read()
                    area = geometry_mask(
                        [mapping(self.aoi)], status.shape, status.transform, invert=True,
                    )
                    np.testing.assert_array_equal(codes, np.where(area, 0, status.nodata))
                    np.testing.assert_array_equal(counts, status.nodata)
        self.assertTrue(valid_scores[0].any())
        self.assertTrue((valid_scores[0] <= valid_scores[1]).all())
        self.assertTrue((valid_scores[1] & ~valid_scores[0]).any())
        self.assertFalse(valid_scores[2].any())
        for predictors, responses in (
            (self.predictors[::-1], self.responses), (self.predictors, self.responses[::-1]),
        ):
            with self.assertRaisesRegex(ValueError, "order"):
                prepared_runner.apply_habitat_condition(
                    calibration, predictors, responses, self.reference_band,
                    self.aoi, self.directory / "mismatch", window_size_pixels=5,
                )
            self.assertFalse((self.directory / "mismatch").exists())

    def test_distance_weight_edits_match_independent_fits(self) -> None:
        """Reuse joint holdouts and raw errors across weight edits after serialization."""
        rows, columns = np.indices(self.reference.shape)
        rain = np.sin(rows + columns / 3)
        rain[3, 4] = -9999
        path = self.write_raster("rain.tif", np.stack((rain, np.full_like(rain, -9999))))
        self.predictors += (RasterBand("rain", path), RasterBand("missing", path, 2))
        original = self.run_model("original")
        saved = prepared_runner.CalibratedHabitatFit.from_fitted(original.fitted)
        calibration = pickle.loads(pickle.dumps(saved))
        self.assertIs(calibration.with_distance_weights({"missing": 2.}), calibration)
        previous = calibration
        for i, weights in enumerate(({"rain": 4.}, {"temperature": 0.5}, None)):
            fresh = run_habitat_condition(
                self.predictors, self.responses, self.reference_band, self.aoi,
                self.directory / f"fresh-{i}", self.configuration,
                categorical_predictor_name="category", predictor_distance_weights=weights,
                samples_per_class_per_block=100, random_seed=17, tile_size_pixels=8,
                window_size_pixels=5, covariance_shrinkage=0.1,
            )
            calibration = calibration.with_distance_weights(weights)
            self.assertIs(calibration.with_distance_weights(weights), calibration)
            self.assertIs(calibration.response_models, previous.response_models)
            self.assertIs(calibration.reference_distribution, previous.reference_distribution)
            got = calibration.environmental_applicability
            expected = fresh.fitted.environmental_applicability
            self.assertEqual(got.validation, expected.validation)
            np.testing.assert_array_equal(got.reference.center, expected.reference.center)
            np.testing.assert_array_equal(got.reference.scale, expected.reference.scale)
            output = prepared_runner.apply_habitat_condition(
                calibration, self.predictors, self.responses, self.reference_band,
                self.aoi, self.directory / f"reused-{i}", window_size_pixels=5,
            )
            self.assert_same_maps(fresh, output)
            if i == 0:
                self.assertNotEqual(
                    got.validation["error_by_distance_quarter"],
                    previous.environmental_applicability.validation["error_by_distance_quarter"],
                )
        self.assertEqual(
            calibration.environmental_applicability.validation,
            previous.environmental_applicability.validation,
        )
        for weights in (
            {"rain": 0.}, {"temperature": -1.}, {"rain": np.nan}, {"missing": np.inf},
            {"category": 1.}, {"unknown": 1.},
        ):
            with self.subTest(weights=weights), self.assertRaisesRegex(ValueError, "Distance"):
                calibration.with_distance_weights(weights)

    def test_parallel_windows_match_serial_maps_and_progress(self) -> None:
        """Reopen all five serial/parallel outputs including holes and partial edges."""
        from scripts.prepared_rasters import PreparedRasterReader

        gap = affine_transform(box(6, 0, 16, 24), [1000, 0, 0, -1000, -6000, 12000])
        self.aoi = self.aoi.difference(gap)
        caller = threading.current_thread()
        original_read = PreparedRasterReader.read_window
        original_write = rasterio.io.DatasetWriter.write

        def checked_read(reader, window, **kwargs):
            self.assertIs(threading.current_thread(), caller)
            return original_read(reader, window, **kwargs)

        def checked_write(writer, *args, **kwargs):
            self.assertIs(threading.current_thread(), caller)
            return original_write(writer, *args, **kwargs)

        runs = []
        events = []
        for workers in (1, 2):
            seen = []

            def record(phase, done, total):
                self.assertIs(threading.current_thread(), caller)
                seen.append((phase, done, total))

            with (
                patch.object(PreparedRasterReader, "read_window", checked_read),
                patch.object(rasterio.io.DatasetWriter, "write", checked_write),
            ):
                runs.append(self.run_model(
                    f"workers-{workers}", self.assessment_band, record, prediction_workers=workers,
                ))
            events.append(seen)
        self.assertEqual(events[0], events[1])
        runs.append(prepared_runner.apply_habitat_condition(
            prepared_runner.CalibratedHabitatFit.from_fitted(runs[0].fitted),
            self.predictors, self.responses, self.reference_band, self.aoi, self.directory / "applied",
            window_size_pixels=5, assessment_mask=self.assessment_band, prediction_workers=2,
        ))
        for run in runs[1:]:
            self.assert_same_maps(runs[0], run)
        for invalid in (0, 3, 1.5, True):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "workers"):
                self.run_model("invalid", prediction_workers=invalid)
            self.assertFalse((self.directory / "invalid").exists())

    def test_two_cpu_forest_fits_predict_in_serial_tree_order(self) -> None:
        """Build trees concurrently and retain exact holdouts, tree order and maps."""
        from sklearn.ensemble import RandomForestRegressor

        self.configuration = replace(self.configuration, family="random_forest")
        jobs = []
        fit = RandomForestRegressor.fit

        def record_fit(
            forest: RandomForestRegressor, design: np.ndarray, response: np.ndarray,
            *, sample_weight: np.ndarray,
        ) -> RandomForestRegressor:
            """Record the fit budget before the model switches to prediction.

            Args:
                forest: Regressor constructed for this fold or final fit.
                design: Transformed predictor rows.
                response: Observed values for those rows.
                sample_weight: Corresponding normalized area weights.

            Returns:
                The normally fitted forest.
            """
            jobs.append(forest.n_jobs)
            return fit(forest, design, response, sample_weight=sample_weight)

        with patch.object(RandomForestRegressor, "fit", record_fit):
            self.run_model("small", prediction_workers=2)
        self.assertEqual(jobs, [1] * (len(self.responses) * (self.configuration.fold_count + 1)))
        jobs.clear()

        rows, columns = np.indices((40, 40))
        temperature = rows * 0.3 + columns * 0.07
        path = self.write_raster("forest.tif", np.stack((
            temperature, np.sin(temperature) + columns * 0.1, rows < 30, columns % 3,
        )))
        self.aoi = box(*self.grid * (0, 40), *self.grid * (40, 0))
        self.predictors = (RasterBand("category", path, 4), RasterBand("temperature", path))
        self.responses = (RasterBand("canopy", path, 2),)
        self.reference_band = RasterBand("reference", path, 3)
        serial = self.run_model("serial")
        with patch.object(RandomForestRegressor, "fit", record_fit):
            parallel = self.run_model("parallel", prediction_workers=2)
        self.assertEqual(jobs, [2] * (self.configuration.fold_count + 1))
        self.assert_same_maps(serial, parallel)
        first = serial.fitted.responses["canopy"]
        second = parallel.fitted.responses["canopy"]
        np.testing.assert_array_equal(first.out_of_fold_expected, second.out_of_fold_expected)
        expected = first.model["regressor"]
        actual = second.model["regressor"]
        self.assertEqual(actual.n_jobs, 1)
        np.testing.assert_array_equal(expected.feature_importances_, actual.feature_importances_)
        for left, right in zip(expected.estimators_, actual.estimators_, strict=True):
            self.assertEqual(left.random_state, right.random_state)
            np.testing.assert_array_equal(left.tree_.feature, right.tree_.feature)
            np.testing.assert_array_equal(left.tree_.threshold, right.tree_.threshold)
            np.testing.assert_array_equal(left.tree_.value, right.tree_.value)

    def test_parallel_window_failure_joins_work_before_cleanup(self) -> None:
        """Force two active windows while cancelling the writer or failing the first worker."""

        original = prepared_runner.predict_raster_window
        remove_tree = prepared_runner.shutil.rmtree
        for failure in ("cancel", "worker"):
            with self.subTest(failure=failure):
                second_entered = threading.Event()
                first_finished = threading.Event()
                second_finished = threading.Event()
                lock = threading.Lock()
                threads = []

                def controlled(*args, **kwargs):
                    with lock:
                        threads.append(threading.current_thread())
                    # Temperature at the first source pixel identifies the first submitted window.
                    if np.isclose(args[0][0, 0, 0], self.values[3, 1, 1]):
                        self.assertTrue(second_entered.wait(10))
                        if failure == "worker":
                            first_finished.set()
                            raise RuntimeError("injected worker failure")
                    else:
                        second_entered.set()
                        self.assertTrue(first_finished.wait(10))
                        result = original(*args, **kwargs)
                        second_finished.set()
                        return result
                    return original(*args, **kwargs)

                def cancel(phase, completed, total):
                    if failure == "cancel" and phase == "Predicting raster windows" and completed == 1:
                        first_finished.set()
                        raise RuntimeError("injected writer cancellation")

                def checked_cleanup(path):
                    self.assertTrue(second_finished.is_set())
                    return remove_tree(path)

                with (
                    patch.object(prepared_runner, "predict_raster_window", controlled),
                    patch.object(prepared_runner.shutil, "rmtree", checked_cleanup),
                ):
                    with self.assertRaisesRegex(RuntimeError, "injected"):
                        self.run_model("interrupted", progress=cancel, prediction_workers=2)
                self.assertEqual(len(threads), 2)
                self.assertTrue(all(not thread.is_alive() for thread in threads))
                self.assertFalse((self.directory / "interrupted").exists())

    def test_refusing_existing_output_preserves_its_contents(self) -> None:
        """Keep pre-existing files outside the runner's cleanup ownership."""
        output = self.directory / "existing"
        output.mkdir()
        marker = output / "keep.txt"
        marker.write_text("keep", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            self.run_model("existing")
        self.assertEqual(marker.read_text(encoding="utf-8"), "keep")

    def test_import_does_not_load_cli_acquisition_or_plotting(self) -> None:
        """Keep the callable runner separate from CLI-specific workflows."""
        result = subprocess.run(
            [sys.executable, "-B", "-c", (
                "import sys; import scripts.prepared_runner; "
                "forbidden = {'scripts.analysis_config', 'scripts.raster_cache_utils', "
                "'scripts.apply_reference_condition_models', 'matplotlib', 'cartopy', 'ee'}; "
                "assert not forbidden.intersection(sys.modules)"
            )], cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
