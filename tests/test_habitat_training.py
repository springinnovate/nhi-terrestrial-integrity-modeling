"""Verify reusable reference-model training without acquisition or reporting."""

from __future__ import annotations

from contextlib import ExitStack, redirect_stdout
from dataclasses import fields, replace
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import habitat_training as training


def _prepare_sample() -> tuple[
    training.PreparedReferenceConditionData, training.IntegrityConfiguration
]:
    """Prepare six spatial blocks with named predictors and missing values.

    Returns:
        Prepared reference/background rows and settings for three validation
        folds. Two rows need one imputed predictor; row 2 is unusable because
        two of its three predictors are missing.
    """

    block = np.repeat(np.arange(6), 8)
    row = np.tile(np.arange(8), 6)
    elevation = block * 0.5 + row * 0.1
    wetness = block * 0.3 - row * 0.2
    land_cover = (block + row) % 3
    reference = row < 4
    table = pd.DataFrame(
        {
            "sampling_block_column": block * 2 + row % 2,
            "sampling_block_row": row % 2,
            "reference_site": reference.astype(np.int8),
            "area_weight_m2": 100.0 + row * 20.0,
            "elevation_m": elevation,
            "wetness": wetness,
            "land_cover": land_cover.astype(np.float64),
            "canopy_fraction": (
                0.2 * elevation + 0.3 * wetness + 0.15 * land_cover
                + 0.02 * np.cos(np.arange(len(row))) + 2.0 * ~reference
            ),
            "constant_response": 1.0,
        }
    )
    table.loc[0, "elevation_m"] = np.nan
    table.loc[1, "land_cover"] = np.nan
    table.loc[2, ["elevation_m", "wetness"]] = np.nan
    configuration = training.IntegrityConfiguration(
        fold_count=3,
        sampling_block_size_meters=1_000,
        validation_block_size_meters=2_000,
        minimum_predictor_coverage=0.8,
        maximum_row_missing_fraction=0.34,
        minimum_response_coverage=0.5,
        spline_knot_count=4,
        ridge_alpha=1.0,
    )
    prepared = training.prepare_reference_condition_data(
        table,
        configuration,
        ("elevation_m", "wetness", "land_cover"),
        "land_cover",
    )
    return prepared, configuration


def _fitting_sample() -> tuple[pd.DataFrame, training.IntegrityConfiguration]:
    """Create two varying responses with different missing reference rows.

    Returns:
        Original sampled columns and scientific settings. The additional constant
        response cannot be fit and must remain in screening diagnostics only.
    """
    prepared, configuration = _prepare_sample()
    table = prepared.table[[
        "sampling_block_column", "sampling_block_row", "reference_site",
        "area_weight_m2", "elevation_m", "wetness", "land_cover",
        "canopy_fraction", "constant_response",
    ]].copy()
    table["productivity"] = (
        0.7 * table["canopy_fraction"] + 0.03 * np.sin(np.arange(len(table)))
    )
    table.loc[8, "canopy_fraction"] = np.nan
    table.loc[[16, 25], "productivity"] = np.nan
    return table, configuration


class HabitatTrainingTest(unittest.TestCase):
    """Exercise named layers, supervised fitting and dependency independence."""

    def test_shares_each_fold_only_for_equal_ordered_training_rows(self) -> None:
        """Reuse training and held-out predictors without pooling different response data."""
        from sklearn.compose import ColumnTransformer
        from sklearn.linear_model import Ridge

        sample, configuration = _fitting_sample()
        # The pair has identical training outside the first fold, but different
        # validation rows there. A third response shares all rows with the first.
        prepared = training.prepare_reference_condition_data(
            sample,
            configuration,
            ("elevation_m", "wetness", "land_cover"),
            "land_cover",
        )
        ready = prepared.table["usable_for_gam"] & prepared.table["reference_site"].eq(
            1
        )
        first_fold = prepared.table.loc[ready, "spatial_fold"].iloc[0]
        row = prepared.table.index[
            ready & prepared.table["spatial_fold"].eq(first_fold)
        ][-1]
        sample["same_rows"] = 2.0 * sample["canopy_fraction"] + np.sin(
            np.arange(len(sample))
        )
        sample["different_holdout"] = sample["same_rows"].copy()
        sample.loc[row, "different_holdout"] = np.nan
        names = ("canopy_fraction", "different_holdout", "same_rows")
        args = dict(
            predictor_names=("elevation_m", "wetness", "land_cover"),
            categorical_predictor_name="land_cover",
            covariance_shrinkage=0.1,
        )
        originals = {
            name: training.fit_habitat_condition(
                sample, configuration, response_names=(name,), **args
            )
            for name in names
        }
        with (
            patch.object(Ridge, "fit", autospec=True, side_effect=Ridge.fit) as separate_fits,
            patch.object(
                ColumnTransformer,
                "fit_transform",
                autospec=True,
                side_effect=ColumnTransformer.fit_transform,
            ) as fitted_designs,
            patch.object(
                ColumnTransformer,
                "transform",
                autospec=True,
                side_effect=ColumnTransformer.transform,
            ) as validation_designs,
        ):
            together = training.fit_habitat_condition(
                sample, configuration, response_names=names, **args
            )
        self.assertEqual(tuple(together.responses), names)
        for name in names:
            got = together.responses[name]
            expected = originals[name].responses[name]
            for attr in ("coef_", "intercept_"):
                np.testing.assert_array_equal(
                    getattr(got.model["regressor"], attr),
                    getattr(expected.model["regressor"], attr),
                )
            self.assertEqual(
                got.model["imputation_values"], expected.model["imputation_values"]
            )
            pd.testing.assert_frame_equal(
                got.training_table, expected.training_table, check_exact=True
            )
            pd.testing.assert_frame_equal(
                got.fold_metrics, expected.fold_metrics, check_exact=True
            )
            self.assertEqual(got.overall_metrics, expected.overall_metrics)
            for attr in (
                "out_of_fold_expected",
                "observed_minus_expected",
                "standardized_departure",
            ):
                np.testing.assert_array_equal(
                    getattr(got, attr), getattr(expected, attr)
                )
        departures = np.column_stack(
            [originals[name].responses[name].standardized_departure for name in names]
        )
        complete = prepared.table["reference_site"].eq(1).to_numpy() & np.isfinite(
            departures
        ).all(axis=1)
        expected_distribution = (
            training.habitat_condition.fit_reference_departure_distribution(
                departures[complete],
                prepared.table.loc[complete, "area_weight_m2"].to_numpy(),
                0.1,
            )
        )
        for field in fields(expected_distribution):
            np.testing.assert_array_equal(
                getattr(together.reference_distribution, field.name),
                getattr(expected_distribution, field.name),
            )
        # First fold: one group. Other folds and all-reference fit: two groups.
        self.assertEqual(fitted_designs.call_count, 1 + 2 * configuration.fold_count)
        self.assertEqual(validation_designs.call_count, 1 + 2 * (configuration.fold_count - 1))
        # Only the singleton group on later folds and the final fit need
        # to recompute the full system through Ridge.fit.
        self.assertEqual(separate_fits.call_count, configuration.fold_count)

    def test_fits_named_layers_and_reports_each_completed_fold(self) -> None:
        """Fit usable reference rows while predicting reference and background."""

        prepared, configuration = _prepare_sample()
        responses = ("canopy_fraction", "constant_response")
        coverage = training.summarize_response_coverage(
            prepared.table, responses, responses, configuration
        ).set_index("response")
        self.assertEqual("fit", coverage.loc["canopy_fraction", "status"])
        self.assertEqual(
            "no_reference_variation",
            coverage.loc["constant_response", "status"],
        )
        completed_folds: list[None] = []
        fitted = training.fit_response_with_spatial_validation(
            prepared,
            "canopy_fraction",
            configuration,
            on_fold_complete=lambda: completed_folds.append(None),
        )

        self.assertEqual(3, len(completed_folds))
        self.assertEqual(23, len(fitted.training_table))
        self.assertTrue(fitted.training_table["reference_site"].eq(1).all())
        self.assertEqual(
            ("elevation_m", "wetness"),
            fitted.model["continuous_predictor_names"],
        )
        self.assertEqual("land_cover", fitted.model["categorical_predictor_name"])
        usable_rows = prepared.table["usable_for_gam"].to_numpy()
        self.assertEqual(47, np.count_nonzero(usable_rows))
        for values in (
            fitted.out_of_fold_expected,
            fitted.observed_minus_expected,
            fitted.standardized_departure,
        ):
            np.testing.assert_array_equal(np.isfinite(values), usable_rows)

    def test_propagates_cancellation_from_the_progress_callback(self) -> None:
        """Stop fitting when the supervising caller cancels after a fold."""

        prepared, configuration = _prepare_sample()
        cancellation = InterruptedError("The caller cancelled this run")
        completed_folds: list[None] = []

        def cancel_after_fold() -> None:
            """Record the completed fold and interrupt the calculation.

            Raises:
                InterruptedError: The caller has cancelled the calculation.
            """

            completed_folds.append(None)
            raise cancellation

        with self.assertRaises(InterruptedError) as raised:
            training.fit_response_with_spatial_validation(
                prepared,
                "canopy_fraction",
                configuration,
                on_fold_complete=cancel_after_fold,
            )
        self.assertIs(cancellation, raised.exception)
        self.assertEqual(1, len(completed_folds))

    def test_fits_named_responses_in_requested_order_with_progress(self) -> None:
        """Screen responses and calibrate only complete reference departures."""
        sample, configuration = _fitting_sample()
        original = sample.copy(deep=True)
        events: list[tuple[str, int, int]] = []

        def report(phase: str, completed: int, total: int) -> None:
            """Record progress while fitting the sample.

            Args:
                phase: Current preparation, fitting or calibration phase.
                completed: Completed steps in this phase.
                total: Total steps in this phase.
            """
            events.append((phase, completed, total))

        fitted = training.fit_habitat_condition(
            sample, configuration,
            predictor_names=("land_cover", "elevation_m", "wetness"),
            categorical_predictor_name="land_cover",
            response_names=("productivity", "constant_response", "canopy_fraction"),
            covariance_shrinkage=0.1, progress=report,
        )
        pd.testing.assert_frame_equal(sample, original)
        self.assertEqual(("elevation_m", "wetness", "land_cover"), fitted.predictor_names)
        self.assertEqual(("productivity", "canopy_fraction"), tuple(fitted.responses))
        self.assertEqual(
            "no_reference_variation",
            fitted.response_coverage.set_index("response").loc["constant_response", "status"],
        )
        for response in fitted.responses.values():
            self.assertTrue(response.training_table["reference_site"].eq(1).all())
        complete_reference = sample["reference_site"].eq(1).to_numpy() & np.all(
            np.isfinite(np.column_stack([
                response.standardized_departure for response in fitted.responses.values()
            ])), axis=1,
        )
        self.assertLess(complete_reference.sum(), sample["reference_site"].sum())
        self.assertEqual(
            complete_reference.sum(), len(fitted.reference_distribution.sorted_reference_distances),
        )
        total_fits = 2 * (configuration.fold_count + 1)
        self.assertEqual(events, [
            ("Preparing model samples", 0, 1), ("Preparing model samples", 1, 1),
            *[("Fitting response models", i, total_fits) for i in range(total_fits + 1)],
            ("Calibrating reference departures", 0, 1),
            ("Calibrating reference departures", 1, 1),
        ])

    def test_validates_whole_blocks_with_usable_reference_measurements(self) -> None:
        """Recover an empty holdout and explain a selection confined to one block."""
        sample, configuration = _fitting_sample()
        block = sample["sampling_block_column"] // 2
        reference = sample["reference_site"].eq(1)
        # Blocks 0 and 3 occupy the same original holdout. One lacks usable
        # predictors at reference sites, the other lacks response measurements.
        sample.loc[reference & block.eq(0), ["elevation_m", "wetness"]] = np.nan
        sample.loc[
            reference & block.eq(3), ["canopy_fraction", "productivity"]
        ] = np.nan
        sample["missing_response"] = np.nan
        arguments = dict(
            predictor_names=("elevation_m", "wetness", "land_cover"),
            categorical_predictor_name="land_cover",
            response_names=(
                "canopy_fraction", "productivity", "constant_response", "missing_response",
            ),
            covariance_shrinkage=0.1,
        )
        fitted = training.fit_habitat_condition(sample, configuration, **arguments)
        self.assertEqual(tuple(fitted.responses), ("canopy_fraction", "productivity"))
        table = fitted.prepared_data.table
        blocks = fitted.prepared_data.block_summary.set_index("validation_block_id")
        np.testing.assert_array_equal(
            table["spatial_fold"], table["validation_block_id"].map(blocks["spatial_fold"])
        )
        self.assertEqual(int(blocks["sampled_reference_rows"].sum()), int(reference.sum()))
        for response in fitted.responses.values():
            held_out = table.loc[
                table["reference_site"].eq(1) & np.isfinite(response.standardized_departure)
            ]
            counts = held_out.groupby("spatial_fold").size()
            self.assertEqual(len(counts), configuration.fold_count)
            self.assertGreaterEqual(counts.min(), 2)
            np.testing.assert_array_equal(counts, response.fold_metrics["validation_reference_rows"])
            self.assertFalse(held_out["validation_block_column"].isin([0, 3]).any())
        self.assertEqual(
            fitted.response_coverage.set_index("response")["status"].to_dict(),
            {
                "canopy_fraction": "fit",
                "productivity": "fit",
                "constant_response": "no_reference_variation",
                "missing_response": "no_reference_values",
            },
        )

        sample["sampling_block_column"] = 0
        with self.assertRaisesRegex(
            ValueError, r"1 spatial block \(2 km wide\).*3 validation groups"
        ):
            training.fit_habitat_condition(sample, configuration, **arguments)

    def test_compact_reference_pixels_calibrate_on_held_out_patches(self) -> None:
        """Calibrate compact and separated references on supported whole-block holdouts."""
        sample, configuration = _fitting_sample()
        sample = sample.loc[sample["reference_site"].eq(1)].iloc[:16].copy()
        sample["sampling_block_column"] = sample["sampling_block_row"] = 0
        sample["row"], sample["column"] = np.divmod(np.arange(16), 4)
        sample["elevation_m"] = sample["column"] + 0.3 * sample["row"]
        sample["canopy_fraction"] = np.sin(np.arange(16)) + 0.2 * sample["elevation_m"]
        arguments = dict(
            predictor_names=("elevation_m", "wetness", "land_cover"),
            categorical_predictor_name="land_cover", response_names=("canopy_fraction",),
            covariance_shrinkage=0.1,
        )
        fitted = training.fit_habitat_condition(
            sample, configuration, local_validation_pixel_size_meters=500, **arguments,
        )
        prepared = fitted.prepared_data
        self.assertEqual(prepared.local_validation_block_pixels, 2)
        by_patch = prepared.table.groupby([
            prepared.table["row"] // 2, prepared.table["column"] // 2,
        ])
        self.assertEqual(by_patch["spatial_fold"].nunique().tolist(), [1, 1, 1, 1])
        response = fitted.responses["canopy_fraction"]
        self.assertTrue(np.isfinite(response.out_of_fold_expected).all())
        self.assertEqual(response.fold_metrics["validation_reference_rows"].sum(), 16)
        self.assertGreaterEqual(response.fold_metrics["validation_reference_rows"].min(), 2)
        self.assertGreaterEqual(
            response.fold_metrics["training_reference_rows"].min(), configuration.spline_knot_count,
        )
        # Across a regional grid boundary the same compact patch still qualifies.
        # Changing only the response values in one holdout cannot train its predictions.
        held_out = prepared.table["spatial_fold"].eq(1).to_numpy()
        altered = sample.copy()
        altered.loc[altered["column"] >= 2, "sampling_block_column"] = 2
        altered.loc[held_out, "canopy_fraction"] += 10
        independent = training.fit_habitat_condition(
            altered, configuration, local_validation_pixel_size_meters=500, **arguments,
        )
        np.testing.assert_array_equal(
            prepared.table["spatial_fold"], independent.prepared_data.table["spatial_fold"],
        )
        np.testing.assert_allclose(
            response.out_of_fold_expected[held_out],
            independent.responses["canopy_fraction"].out_of_fold_expected[held_out],
        )
        regional = replace(configuration, fold_count=5, spline_knot_count=6)
        minimum = training.fit_habitat_condition(
            sample.iloc[:8], regional, local_validation_pixel_size_meters=500, **arguments,
        )
        metrics = minimum.responses["canopy_fraction"].fold_metrics
        self.assertEqual(metrics["validation_reference_rows"].tolist(), [2, 2, 2, 2])
        self.assertEqual(metrics["training_reference_rows"].tolist(), [6, 6, 6, 6])
        with self.assertRaisesRegex(ValueError, "7 usable reference pixels"):
            training.fit_habitat_condition(
                sample.iloc[:7], regional, local_validation_pixel_size_meters=500, **arguments,
            )
        # Spread the columns over four 2 km blocks. Five requested folds can
        # retain the regional width by leaving one whole measured block out.
        separated = sample.assign(column=sample["column"] * 4)
        separated["sampling_block_column"] = separated["column"] // 2
        fewer = training.fit_habitat_condition(
            separated, regional, local_validation_pixel_size_meters=500, **arguments,
        )
        self.assertIsNone(fewer.prepared_data.local_validation_block_pixels)
        metrics = fewer.responses["canopy_fraction"].fold_metrics
        self.assertEqual(metrics["validation_reference_rows"].tolist(), [4] * 4)
        self.assertEqual(metrics["training_reference_rows"].tolist(), [12] * 4)
        blocks = fewer.prepared_data.table.groupby("validation_block_id")["spatial_fold"]
        self.assertTrue(blocks.nunique().eq(1).all())

        # A block with just one measurement can be grouped with another block.
        sparse = separated.loc[(separated["column"] < 12) | (separated["row"] == 0)]
        combined = training.fit_habitat_condition(
            sparse, regional, local_validation_pixel_size_meters=500, **arguments,
        )
        self.assertIsNone(combined.prepared_data.local_validation_block_pixels)
        metrics = combined.responses["canopy_fraction"].fold_metrics
        self.assertEqual(sorted(metrics["validation_reference_rows"]), [4, 4, 5])

        # Leave one distant measured pixel and a dense patch. Holding out the
        # entire dense regional block would leave just one training pixel.
        isolated = sample.copy()
        isolated.loc[isolated.index[-1], "column"] += 20
        isolated["sampling_block_column"] = isolated["column"] // 2
        patches = training.fit_habitat_condition(
            isolated, regional, local_validation_pixel_size_meters=500, **arguments,
        )
        self.assertIsNotNone(patches.prepared_data.local_validation_block_pixels)
        metrics = patches.responses["canopy_fraction"].fold_metrics
        self.assertEqual(metrics["validation_reference_rows"].sum(), 16)
        self.assertGreaterEqual(metrics["validation_reference_rows"].min(), 2)
        self.assertGreaterEqual(metrics["training_reference_rows"].min(), 6)

        altered.loc[altered["column"] >= 2, "column"] += 16
        altered["sampling_block_column"] = altered["column"] // 2
        with self.assertRaisesRegex(ValueError, "insufficient_spatial_fold_support"):
            training.fit_habitat_condition(altered, configuration, **arguments)
        two_blocks = training.fit_habitat_condition(
            altered, configuration, local_validation_pixel_size_meters=500, **arguments,
        )
        metrics = two_blocks.responses["canopy_fraction"].fold_metrics
        self.assertEqual(metrics["validation_reference_rows"].tolist(), [8, 8])

    def test_matches_cli_models_diagnostics_and_reference_calibration(self) -> None:
        """Round-trip each family and its own calibration through the CLI artifacts."""
        for family in ("ridge", "lasso", "random_forest", "xgboost"):
            with self.subTest(family=family):
                self.check_cli_model_family(family)

    def check_cli_model_family(self, family: str) -> None:
        from scripts import fit_grassland_integrity_parameters as cli
        from scripts.analysis_config import load_analysis_configuration
        from scripts.apply_reference_condition_models import (
            build_reference_departure_calibration, load_response_models,
        )
        from scripts.habitat_condition import predict_expected_response

        sample, configuration = _fitting_sample()
        configuration = replace(configuration, family=family)
        sample = sample.rename(columns={
            "elevation_m": "y2018_d20_predictor", "wetness": "y2018_d24_predictor",
            "land_cover": "y2018_d35_predictor", "canopy_fraction": "y2018_d02_response",
            "productivity": "y2018_d03_response", "constant_response": "y2018_d17_response",
        })
        predictors = ("y2018_d20_predictor", "y2018_d24_predictor", "y2018_d35_predictor")
        responses = ("y2018_d03_response", "y2018_d17_response", "y2018_d02_response")
        actual = training.fit_habitat_condition(
            sample, configuration, predictor_names=predictors,
            categorical_predictor_name=predictors[-1], response_names=responses,
            covariance_shrinkage=0.1,
        )
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            path = Path(directory)
            sample_path = path / "sample.parquet"
            sample.to_parquet(sample_path, index=False)
            for figure in (
                "create_fold_map", "create_model_performance_figure",
                "create_observed_expected_figure", "create_residual_summary_figure",
                "create_deviation_correlation_figure",
            ):
                stack.enter_context(patch.object(cli, figure))
            with redirect_stdout(io.StringIO()):
                run = cli.run_integrity_parameter_gams(
                    sample_path, path / "cli", configuration,
                    load_analysis_configuration(), requested_responses=responses,
                    show_progress=False, create_partial_figures=False,
                )
            predictions = pd.read_parquet(run.predictions_path)
            coverage = pd.read_csv(run.response_coverage_path).set_index("response")
            pd.testing.assert_frame_equal(
                actual.response_coverage.set_index("response").sort_index(),
                coverage[list(actual.response_coverage.columns[1:])].sort_index(),
            )
            pd.testing.assert_frame_equal(
                actual.prepared_data.table, predictions[list(actual.prepared_data.table.columns)],
            )
            metrics = pd.read_csv(run.response_metrics_path).set_index("response")
            folds = pd.read_csv(run.fold_metrics_path)
            # A previous run's unused model in this directory must be ignored.
            (run.output_directory / "models" / "unused_reference_condition_gam.joblib").touch()
            metadata, models, _ = load_response_models(run.output_directory)
            self.assertEqual(metadata["configuration"]["family"], family)
            by_name = {model.response_name: model for model in models}
            ordered_models = tuple(by_name[name] for name in actual.responses)
            cli_calibration = build_reference_departure_calibration(
                run.output_directory, ordered_models, covariance_shrinkage=0.1,
            )
            expected_distribution = cli_calibration.distribution
            library_quarters = actual.environmental_applicability.validation["error_by_distance_quarter"]
            cli_quarters = cli_calibration.applicability.validation["error_by_distance_quarter"]
            for library, cli in zip(library_quarters, cli_quarters, strict=True):
                self.assertEqual(library["reference_pixels"], cli["reference_pixels"])
                for response, error in library["mean_absolute_error"].items():
                    self.assertAlmostEqual(error, cli["mean_absolute_error"][response])
            for name, fitted in actual.responses.items():
                band = by_name[name].response_band
                self.assertEqual(by_name[name].bundle["family"], family)
                for suffix, values in (
                    ("expected_reference_oof", fitted.out_of_fold_expected),
                    ("observed_minus_expected_oof", fitted.observed_minus_expected),
                    ("standardized_deviation_oof", fitted.standardized_departure),
                ):
                    np.testing.assert_array_equal(values, predictions[f"{band}_{suffix}"])
                for metric, value in fitted.overall_metrics.items():
                    self.assertAlmostEqual(value, metrics.loc[name, f"overall_{metric}"])
                pd.testing.assert_frame_equal(
                    fitted.fold_metrics,
                    folds.loc[folds["response"].eq(name), list(fitted.fold_metrics.columns)].reset_index(drop=True),
                )
                np.testing.assert_allclose(
                    predict_expected_response(fitted.model, sample),
                    predict_expected_response(by_name[name].bundle, sample), rtol=0, atol=0,
                )
            for field in fields(expected_distribution):
                np.testing.assert_allclose(
                    getattr(actual.reference_distribution, field.name),
                    getattr(expected_distribution, field.name), rtol=1e-12, atol=1e-14,
                )

    def test_stops_after_a_cancelled_fold_and_reports_unfittable_responses(self) -> None:
        """Propagate caller cancellation and explain scientific screening failures."""
        sample, configuration = _fitting_sample()
        arguments = dict(
            predictor_names=("elevation_m", "wetness", "land_cover"),
            categorical_predictor_name="land_cover", covariance_shrinkage=0.1,
        )
        completed: list[int] = []

        def cancel(phase: str, count: int, total: int) -> None:
            """Cancel after the first validation fit, before later model work.

            Args:
                phase: Current preparation, fitting or calibration phase.
                count: Completed steps in this phase.
                total: Total steps in this phase.

            Raises:
                InterruptedError: After the first validation fit.
            """
            if phase == "Fitting response models" and count:
                completed.append(count)
                raise InterruptedError("cancel fitting")

        with self.assertRaisesRegex(InterruptedError, "cancel fitting"):
            training.fit_habitat_condition(
                sample, configuration, response_names=("canopy_fraction", "productivity"),
                progress=cancel, **arguments,
            )
        self.assertEqual([1], completed)
        with self.assertRaisesRegex(ValueError, "constant_response.*no_reference_variation"):
            training.fit_habitat_condition(
                sample, configuration, response_names=("constant_response",), **arguments,
            )

        # Background values keep the predictor above the area coverage threshold.
        reference = sample["reference_site"].eq(1)
        sample.loc[~reference, "area_weight_m2"] *= 10
        sample["productivity"] = 2 * sample["canopy_fraction"]
        assigned, _ = training.assign_spatial_folds(sample, configuration)
        training_reference = reference & assigned["spatial_fold"].ne(1)
        for predictor, missing in (
            ("wetness", reference),
            ("wetness", training_reference),
            ("land_cover", training_reference),
        ):
            case = sample.copy()
            case.loc[missing, predictor] = np.nan
            with self.subTest(predictor=predictor, missing_rows=missing.sum()):
                with self.assertRaisesRegex(
                    ValueError,
                    rf"'{predictor}'.*no usable reference values.*spatial fold 1.*"
                    r"canopy_fraction, productivity.*remove",
                ):
                    training.fit_habitat_condition(
                        case, configuration, response_names=("canopy_fraction", "productivity"),
                        **arguments,
                    )

    def test_rejects_nonpositive_or_nonfinite_validation_rmse(self) -> None:
        """Prevent undefined standardized residuals from reaching calibration."""
        sample, configuration = _fitting_sample()
        for rmse in (0.0, np.nan):
            with self.subTest(rmse=rmse), patch.object(
                training, "calculate_regression_metrics", return_value={"weighted_rmse": rmse},
            ), self.assertRaisesRegex(ValueError, "canopy_fraction.*RMSE"):
                training.fit_habitat_condition(
                    sample, configuration,
                    predictor_names=("elevation_m", "wetness", "land_cover"),
                    categorical_predictor_name="land_cover", response_names=("canopy_fraction",),
                    covariance_shrinkage=0.1,
                )

    def test_calculates_without_workflow_or_raster_imports(self) -> None:
        """Prepare and fit in a fresh process without CLI or plotting modules."""

        script = f'''
import runpy
import sys
namespace = runpy.run_path({str(Path(__file__).resolve())!r})
prepared, configuration = namespace["_prepare_sample"]()
namespace["training"].fit_response_with_spatial_validation(
    prepared, "canopy_fraction", configuration)
sample, configuration = namespace["_fitting_sample"]()
namespace["training"].fit_habitat_condition(
    sample, configuration,
    predictor_names=("elevation_m", "wetness", "land_cover"),
    categorical_predictor_name="land_cover",
    response_names=("canopy_fraction", "productivity"), covariance_shrinkage=0.1)
for name in sys.modules:
    assert not (
        name.startswith("scripts.")
        and name not in {{"scripts.habitat_training", "scripts.habitat_condition",
                          "scripts.environmental_applicability", "scripts.estimator_settings"}}
    ), name
    assert name.split(".")[0] not in {{"matplotlib", "rasterio", "ee", "tomllib"}}, name
'''
        result = subprocess.run(
            [sys.executable, "-B", "-c", script],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
