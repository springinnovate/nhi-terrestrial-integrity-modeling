"""Tests for spatially validated ecological-response additive models."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import joblib
import numpy as np
import pandas as pd

from scripts import habitat_training
from scripts.habitat_training import IntegrityConfiguration, calculate_regression_metrics
from scripts.habitat_condition import predict_expected_response
from scripts.fit_grassland_integrity_parameters import (
    create_model_performance_figure,
    create_observed_expected_figure,
    resolve_response_names,
    run_integrity_parameter_gams,
    summarize_response_coverage,
)
from scripts.analysis_config import load_analysis_configuration
from scripts.reference_condition_utils import (
    SPATIAL_FOLD_COLORS,
    prepare_reference_condition_data,
)


class FitGrasslandIntegrityParametersTest(unittest.TestCase):
    """Verify response screening, spatial fitting, and output artifacts."""

    def setUp(self) -> None:
        """Create an isolated output directory and compact test settings."""

        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.temporary_path = Path(self.temporary_directory.name)
        self.integrity_configuration = IntegrityConfiguration(
            fold_count=5,
            sampling_block_size_meters=25_000,
            validation_block_size_meters=100_000,
            minimum_predictor_coverage=0.80,
            maximum_row_missing_fraction=0.20,
            minimum_response_coverage=0.50,
            spline_knot_count=4,
            ridge_alpha=1.0,
        )
        self.analysis_configuration = replace(
            load_analysis_configuration(),
            display_name="Example",
        )

    def _create_sample_table(self) -> pd.DataFrame:
        """Create ten spatial blocks with reference and background responses.

        Returns:
            pandas.DataFrame: Synthetic sample rows containing spatial fields,
            reference labels, environmental predictors, and ecological
            responses.
        """

        records = []
        random_generator = np.random.default_rng(731)
        for validation_block_column in range(10):
            for row_in_block in range(12):
                reference_site = int(row_in_block < 5)
                record = {
                    "longitude": -115.0 + validation_block_column * 0.5,
                    "latitude": 42.0 + row_in_block * 0.04,
                    "sampling_block_column": (
                        validation_block_column * 4 + row_in_block % 4
                    ),
                    "sampling_block_row": row_in_block % 4,
                    "reference_site": reference_site,
                    "area_weight_m2": float(600_000 + row_in_block * 20_000),
                }
                for band_number in range(20, 40):
                    predictor_name = f"y2018_d{band_number:02d}_predictor"
                    if band_number == 35:
                        value = float((validation_block_column + row_in_block) % 4 + 11)
                    else:
                        value = (
                            band_number * 0.05
                            + validation_block_column * 0.07
                            + row_in_block * 0.025
                            + random_generator.normal(0.0, 0.01)
                        )
                    record[predictor_name] = value

                environmental_signal = (
                    0.8 * record["y2018_d20_predictor"]
                    - 0.3 * record["y2018_d24_predictor"]
                    + 0.05 * record["y2018_d35_predictor"]
                )
                background_shift = 4.0 if reference_site == 0 else 0.0
                for band_number in range(2, 20):
                    response_name = f"y2018_d{band_number:02d}_response"
                    if band_number in (5, 7):
                        value = np.nan
                    elif band_number == 17:
                        value = 1.0
                    else:
                        value = (
                            band_number
                            + environmental_signal * (0.3 + band_number / 100.0)
                            + background_shift
                            + random_generator.normal(0.0, 0.025)
                        )
                    record[response_name] = value
                records.append(record)
        return pd.DataFrame.from_records(records)

    def test_resolves_response_band_aliases_and_full_names(self) -> None:
        """Accept dNN selectors while retaining raster column names.

        Returns:
            None: The test asserts ordered alias resolution and duplicate
            removal.
        """

        sample_table = self._create_sample_table()

        resolved = resolve_response_names(
            sample_table.columns,
            ["d02", "11", "y2018_d18_response", "d02"],
            self.analysis_configuration,
        )

        self.assertEqual(
            (
                "y2018_d02_response",
                "y2018_d11_response",
                "y2018_d18_response",
            ),
            resolved,
        )

    def test_calculates_area_weighted_regression_metrics(self) -> None:
        """Give a high-area miss more influence than low-area observations."""

        metrics = calculate_regression_metrics(
            np.array([0.0, 1.0, 2.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([1.0, 1.0, 8.0]),
        )

        self.assertAlmostEqual(np.sqrt(3.2), metrics["weighted_rmse"])
        self.assertAlmostEqual(1.6, metrics["weighted_mae"])
        self.assertAlmostEqual(1.0 - 32.0 / 4.1, metrics["weighted_r2"])

    def test_filters_invalid_and_zero_weight_regression_pairs(self) -> None:
        """Exclude unusable pairs before passing arrays to metric APIs."""

        metrics = calculate_regression_metrics(
            np.array([0.0, 1.0, 2.0, 3.0, np.nan]),
            np.array([0.0, 0.0, 2.0, 10.0, 1.0]),
            np.array([1.0, 3.0, 0.0, np.nan, 5.0]),
        )

        self.assertAlmostEqual(np.sqrt(0.75), metrics["weighted_rmse"])
        self.assertAlmostEqual(0.75, metrics["weighted_mae"])
        self.assertAlmostEqual(-3.0, metrics["weighted_r2"])
        self.assertAlmostEqual(0.75, metrics["weighted_bias"])
        self.assertTrue(np.isnan(metrics["weighted_spearman"]))

    def test_reports_constant_observation_r2_as_undefined(self) -> None:
        """Preserve NaN R2 instead of forcing a finite convenience score."""

        metrics = calculate_regression_metrics(
            np.array([2.0, 2.0, 2.0]),
            np.array([2.0, 1.0, 3.0]),
            np.array([1.0, 2.0, 3.0]),
        )

        self.assertTrue(np.isnan(metrics["weighted_r2"]))
        self.assertAlmostEqual(np.sqrt(5.0 / 6.0), metrics["weighted_rmse"])
        self.assertAlmostEqual(5.0 / 6.0, metrics["weighted_mae"])

    def test_marks_missing_and_constant_reference_responses_unfit(self) -> None:
        """Explain why unusable response bands are skipped."""

        sample_table = self._create_sample_table()
        prepared = prepare_reference_condition_data(
            sample_table,
            self.integrity_configuration,
            self.analysis_configuration,
        )
        response_names = tuple(
            f"y2018_d{band_number:02d}_response" for band_number in range(2, 20)
        )

        coverage = summarize_response_coverage(
            prepared.table,
            response_names,
            response_names,
            self.integrity_configuration,
            self.analysis_configuration,
        ).set_index("response_band")

        self.assertEqual("no_reference_values", coverage.loc["d05", "status"])
        self.assertEqual("no_reference_values", coverage.loc["d07", "status"])
        self.assertEqual("no_reference_variation", coverage.loc["d17", "status"])
        self.assertEqual("fit", coverage.loc["d02", "status"])

    def test_colors_observed_expected_points_by_spatial_fold(self) -> None:
        """Reuse the fold-map palette for cross-validation prediction points."""

        scored_table = pd.DataFrame(
            {
                "reference_site": np.ones(5, dtype=np.int8),
                "spatial_fold": np.arange(1, 6, dtype=np.int16),
                "area_weight_m2": np.ones(5),
                "y2018_d02_response": np.arange(5, dtype=np.float64),
                "d02_expected_reference_oof": np.arange(5, dtype=np.float64),
            }
        )
        response_metrics = pd.DataFrame(
            {
                "response": ["y2018_d02_response"],
                "response_band": ["d02"],
                "display_name": ["NDVI 95th percentile"],
                "overall_weighted_r2": [1.0],
                "overall_weighted_spearman": [1.0],
            }
        )

        with mock.patch("matplotlib.axes.Axes.scatter", autospec=True) as scatter:
            create_observed_expected_figure(
                scored_table,
                response_metrics,
                self.integrity_configuration,
                "Example Ecoregion",
                self.temporary_path / "observed_vs_expected.png",
            )

        self.assertEqual(
            list(SPATIAL_FOLD_COLORS[:5]),
            scatter.call_args.kwargs["color"],
        )

    def test_colors_model_performance_points_by_spatial_fold(self) -> None:
        """Reuse the fold-map palette for each response's per-fold metrics."""

        response_metrics = pd.DataFrame(
            {
                "response_band": ["d02"],
                "display_name": ["NDVI 95th percentile"],
                "overall_weighted_r2": [0.6],
                "overall_weighted_spearman": [0.7],
            }
        )
        fold_metrics = pd.DataFrame(
            {
                "response_band": ["d02"] * 5,
                "spatial_fold": np.arange(1, 6, dtype=np.int16),
                "weighted_r2": np.linspace(0.4, 0.8, 5),
                "weighted_spearman": np.linspace(0.5, 0.9, 5),
            }
        )

        with mock.patch("matplotlib.axes.Axes.scatter", autospec=True) as scatter:
            create_model_performance_figure(
                response_metrics,
                fold_metrics,
                self.integrity_configuration,
                "Example Ecoregion",
                self.temporary_path / "response_model_performance.png",
            )

        fold_scatter_calls = [scatter.call_args_list[0], scatter.call_args_list[2]]
        for scatter_call in fold_scatter_calls:
            self.assertEqual(
                list(SPATIAL_FOLD_COLORS[:5]),
                scatter_call.kwargs["color"],
            )

    def test_shared_training_preserves_missing_data_results(self) -> None:
        """Match the original CLI's fold fitting with predictor and response gaps."""

        sample = self._create_sample_table()
        sample.loc[0, "y2018_d20_predictor"] = np.nan
        sample.loc[1, "y2018_d35_predictor"] = np.nan
        sample.loc[2, [f"y2018_d{band}_predictor" for band in range(20, 25)]] = np.nan
        sample.loc[3, "y2018_d02_response"] = np.nan
        sample.loc[7, "y2018_d22_predictor"] = np.nan
        prepared = prepare_reference_condition_data(
            sample, self.integrity_configuration, self.analysis_configuration,
        )
        self.assertEqual(119, int(prepared.table["usable_for_gam"].sum()))
        # Recorded from the complete CLI at 029752c0854da3b8 before extraction.
        for response_name, expected_rmse, expected_predictions in [
            (
                "y2018_d02_response",
                0.02674556265243113,
                [2.3488264315846523, 2.3504923679526297, np.nan, 2.390433077949166, 2.3748926203596974, 2.443560414679702],
            ),
            (
                "y2018_d11_response",
                0.03558167475813667,
                [11.420266964304467, 11.41372443548002, np.nan, 11.465174983638958, 11.507518543381165, 11.519099393231302],
            )
        ]:
            with self.subTest(response=response_name):
                fitted = habitat_training.fit_response_with_spatial_validation(
                    prepared, response_name, self.integrity_configuration,
                )
                np.testing.assert_allclose(
                    fitted.overall_metrics["weighted_rmse"], expected_rmse,
                    rtol=1e-10, atol=1e-10,
                )
                np.testing.assert_allclose(
                    fitted.out_of_fold_expected[[0, 1, 2, 3, 60, 119]],
                    expected_predictions,
                    rtol=1e-10, atol=1e-10, equal_nan=True,
                )

    def test_runs_selected_response_models_and_writes_reports(self) -> None:
        """Persist reloadable models, held-out deviations, metrics, and figures."""

        sample_path = self.temporary_path / "example_spatial_sample.parquet"
        output_directory = self.temporary_path / "integrity_parameters"
        source_table = self._create_sample_table()
        source_table.to_parquet(sample_path, compression="zstd", index=False)

        report = io.StringIO()
        with contextlib.redirect_stdout(report):
            summary = run_integrity_parameter_gams(
                sample_path,
                output_directory,
                self.integrity_configuration,
                self.analysis_configuration,
                requested_responses=("d02", "d11", "d17"),
                show_progress=False,
                create_partial_figures=True,
            )

        predictions = pd.read_parquet(summary.predictions_path)
        response_coverage = pd.read_csv(summary.response_coverage_path).set_index(
            "response_band"
        )
        fold_metrics = pd.read_csv(summary.fold_metrics_path)
        response_metrics = pd.read_csv(summary.response_metrics_path)
        metadata = json.loads(summary.metadata_path.read_text(encoding="utf-8"))
        fitted_model = joblib.load(summary.model_paths[0])

        # Numerical results recorded from the complete CLI at 029752c0854da3b8.
        np.testing.assert_allclose(
            response_metrics.loc[
                response_metrics["response_band"].eq("d02"),
                "reference_residual_rmse_oof",
            ],
            [0.027126324322570252],
            rtol=1e-10,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            predictions.loc[[0, 2, 60, 119], "d02_expected_reference_oof"],
            [2.349602221631895, 2.387848653614371, 2.3748926203596974, 2.444315551225902],
            rtol=1e-10,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            response_metrics.loc[
                response_metrics["response_band"].eq("d11"),
                "reference_residual_rmse_oof",
            ],
            [0.03507485558323178],
            rtol=1e-10,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            predictions.loc[[0, 2, 60, 119], "d11_expected_reference_oof"],
            [11.413869388410703, 11.446529994870238, 11.507518543381165, 11.517858484575665],
            rtol=1e-10,
            atol=1e-10,
        )

        self.assertEqual(120, summary.sampled_rows)
        self.assertEqual(120, summary.usable_rows)
        self.assertEqual(2, summary.fitted_responses)
        self.assertEqual(10, len(fold_metrics))
        self.assertEqual({"d02", "d11"}, set(response_metrics["response_band"]))
        self.assertEqual(
            "no_reference_variation", response_coverage.loc["d17", "status"]
        )
        self.assertEqual(7, len(summary.figure_paths))
        expected_diagnostic_figure_names = {
            "example_spatial_folds.png",
            "example_response_model_performance.png",
            "example_observed_vs_expected.png",
            "example_reference_deviation_distributions.png",
            "example_response_deviation_correlation.png",
        }
        self.assertEqual(
            expected_diagnostic_figure_names,
            {path.name for path in summary.figure_paths[:5]},
        )
        self.assertTrue(
            all(
                path.exists() and path.stat().st_size > 1_000
                for path in summary.figure_paths
            )
        )
        self.assertTrue(
            predictions.loc[predictions["usable_for_gam"], "d02_expected_reference_oof"]
            .notna()
            .all()
        )
        self.assertGreater(
            predictions.loc[
                predictions["reference_site"].eq(0),
                "d02_observed_minus_expected_oof",
            ].median(),
            2.0,
        )
        reloaded_predictions = predict_expected_response(
            fitted_model,
            predictions.loc[:4],
        )
        self.assertEqual(5, len(reloaded_predictions))
        self.assertEqual(
            "one regularized additive ridge regression per response",
            metadata["model"]["family"],
        )
        self.assertEqual(
            self.analysis_configuration.configuration_sha256,
            metadata["analysis_configuration"]["sha256"],
        )
        self.assertEqual(
            self.analysis_configuration.configuration_sha256,
            fitted_model["analysis_configuration_sha256"],
        )
        self.assertFalse(metadata["model"]["human_impact_predictors"])
        self.assertIn("Grassland ecological-response model validation (ridge)", report.getvalue())
        model_selection_report = summary.report_path.read_text()
        self.assertIn("Important scope limit", model_selection_report)
        for figure_name in expected_diagnostic_figure_names:
            self.assertIn(f"figures/{figure_name}", model_selection_report)


if __name__ == "__main__":
    unittest.main()
