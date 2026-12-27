"""Prepare sampled rows and fit responses with spatial cross-validation."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from . import habitat_condition
from .environmental_applicability import EnvironmentalApplicability, ReferenceEnvironments
from .estimator_settings import EstimatorSettings


REGRESSION_METRIC_NAMES = (
    "weighted_r2",
    "weighted_rmse",
    "weighted_mae",
    "weighted_spearman",
    "weighted_bias",
)


@dataclass(frozen=True)
class ReferenceConditionConfiguration:
    """Settings shared by reference-condition preparation and model fitting.

    Attributes:
        fold_count: Number of spatial cross-validation folds.
        sampling_block_size_meters: Width of source sampling blocks.
        validation_block_size_meters: Width of grouped validation blocks.
        minimum_predictor_coverage: Minimum represented-area coverage needed
            to retain a predictor.
        maximum_row_missing_fraction: Largest retained-predictor missing
            fraction allowed for a modeled row.
        spline_knot_count: Number of knots for each continuous spline term.
    """

    fold_count: int
    sampling_block_size_meters: int
    validation_block_size_meters: int
    minimum_predictor_coverage: float
    maximum_row_missing_fraction: float
    spline_knot_count: int


@dataclass(frozen=True)
class IntegrityConfiguration(ReferenceConditionConfiguration, EstimatorSettings):
    """Settings for ecological-response screening and fitting.

    Attributes:
        minimum_response_coverage: Minimum represented reference-site area
            coverage needed to fit an ecological response.
        ridge_alpha: L2 regularization strength for ridge fits.
    """

    minimum_response_coverage: float
    ridge_alpha: float

    @property
    def minimum_training_rows(self) -> int:
        """Minimum measured references outside a held-out fold for this estimator."""
        return max(2, self.spline_knot_count) if self.uses_splines else 2


@dataclass(frozen=True)
class PreparedReferenceConditionData:
    """Sample table prepared for reference-condition model fitting.

    Attributes:
        table: Input rows with validation-block, fold, and missingness fields.
        block_summary: One row per grouped validation block.
        predictor_coverage: Coverage and retention diagnostics by predictor.
        retained_predictor_names: Predictor columns retained for modeling.
        excluded_predictor_names: Predictor columns removed for low coverage.
        continuous_predictor_names: Retained continuous predictor columns.
        categorical_predictor_name: Retained categorical predictor column.
        local_validation_block_pixels: Side of a local square holdout block in input
            raster pixels, or None when using the configured regional blocks.
    """

    table: pd.DataFrame
    block_summary: pd.DataFrame
    predictor_coverage: pd.DataFrame
    retained_predictor_names: tuple[str, ...]
    excluded_predictor_names: tuple[str, ...]
    continuous_predictor_names: tuple[str, ...]
    categorical_predictor_name: str | None
    local_validation_block_pixels: int | None = None


def weighted_quantiles(
    values: np.ndarray,
    weights: np.ndarray,
    quantiles: Sequence[float],
) -> np.ndarray:
    """Calculate quantiles of values representing unequal amounts of area.

    Args:
        values: One-dimensional numeric observations.
        weights: Positive represented-area weight for each observation.
        quantiles: Requested probabilities between zero and one.

    Returns:
        Weighted quantile values in requested order.
    """

    numeric_values = np.asarray(values, dtype=np.float64)
    numeric_weights = np.asarray(weights, dtype=np.float64)
    requested_quantiles = np.asarray(quantiles, dtype=np.float64)
    valid = (
        np.isfinite(numeric_values)
        & np.isfinite(numeric_weights)
        & (numeric_weights > 0)
    )
    sorted_offsets = np.argsort(numeric_values[valid], kind="stable")
    sorted_values = numeric_values[valid][sorted_offsets]
    sorted_weights = numeric_weights[valid][sorted_offsets]
    cumulative_probabilities = np.cumsum(sorted_weights) / np.sum(sorted_weights)
    # The empirical quantile is the first value whose cumulative represented
    # area reaches the requested share of the represented area.
    quantile_offsets = np.searchsorted(
        cumulative_probabilities,
        requested_quantiles,
        side="left",
    )
    quantile_offsets = np.clip(quantile_offsets, 0, len(sorted_values) - 1)
    return sorted_values[quantile_offsets]


def assign_spatial_folds(
    sample_table: pd.DataFrame,
    configuration: ReferenceConditionConfiguration,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Group sampling blocks and balance them across spatial folds.

    Whole validation blocks remain in one fold. Blocks containing reference
    sites are assigned first to balance represented reference area, after
    which other blocks are assigned to balance total represented area.

    Args:
        sample_table: Spatial sample with block indices, labels, and area.
        configuration: Spatial block sizes and requested fold count.

    Returns:
        Copy of the table with validation-block and fold fields, plus one row
        per block containing assignment diagnostics.
    """

    sampling_blocks_per_validation_side = (
        configuration.validation_block_size_meters
        // configuration.sampling_block_size_meters
    )
    assigned_table, block_summary = _group_validation_blocks(
        sample_table,
        sample_table["sampling_block_column"].astype(np.int64) // sampling_blocks_per_validation_side,
        sample_table["sampling_block_row"].astype(np.int64) // sampling_blocks_per_validation_side,
    )
    fold_by_block = _balance_spatial_folds(
        block_summary, block_summary["represented_reference_area_m2"], configuration.fold_count,
    )
    for records in (assigned_table, block_summary):
        records["spatial_fold"] = (
            records["validation_block_id"].map(fold_by_block).astype(np.int16)
        )
    return assigned_table, block_summary


def _group_validation_blocks(
    table: pd.DataFrame, columns: pd.Series, rows: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Index square holdout blocks and summarize the sampled area in each.

    Args:
        table: Sample rows with reference labels and represented-area weights.
        columns: Validation-grid column for each row in table order.
        rows: Validation-grid row for each row in table order.

    Returns:
        A fresh sample table and one area summary per block, with identical
        one-based block IDs ordered by column and row.
    """
    assigned_table = table.assign(
        validation_block_column=columns, validation_block_row=rows,
    ).reset_index(drop=True)
    assigned_table["validation_block_id"] = (
        assigned_table.groupby(["validation_block_column", "validation_block_row"], sort=True)
        .ngroup() + 1
    )
    assigned_table["reference_area_m2"] = (
        assigned_table["area_weight_m2"] * assigned_table["reference_site"]
    )
    block_summary = assigned_table.groupby(
        [
            "validation_block_id",
            "validation_block_column",
            "validation_block_row",
        ],
        as_index=False,
        sort=True,
    ).agg(
        sampled_rows=("reference_site", "size"),
        sampled_reference_rows=("reference_site", "sum"),
        represented_area_m2=("area_weight_m2", "sum"),
        represented_reference_area_m2=("reference_area_m2", "sum"),
    )
    assigned_table.drop(columns="reference_area_m2", inplace=True)
    return assigned_table, block_summary


def _balance_spatial_folds(
    block_summary: pd.DataFrame, reference_weights: pd.Series, fold_count: int,
) -> dict[int, int]:
    """Assign whole blocks to folds, balancing reference weights before total area.

    Args:
        block_summary: One row per validation block with its ID and represented area.
        reference_weights: Reference area or measured pixel count on the same index.
        fold_count: Requested number of spatial holdouts.

    Returns:
        One-based fold number for every validation block ID.
    """
    blocks = block_summary.assign(reference_weight=reference_weights)
    reference_blocks = blocks[blocks["reference_weight"] > 0].sort_values(
        ["reference_weight", "represented_area_m2"],
        ascending=False,
    )
    fold_reference_weights = np.zeros(fold_count, dtype=np.float64)
    fold_total_areas = np.zeros(fold_count, dtype=np.float64)
    fold_block_counts = np.zeros(fold_count, dtype=np.int64)
    fold_by_block_id: dict[int, int] = {}
    for block in reference_blocks.itertuples(index=False):
        fold_offset = min(
            range(fold_count),
            key=lambda offset: (
                fold_reference_weights[offset],
                fold_total_areas[offset],
                fold_block_counts[offset],
                offset,
            ),
        )
        fold_by_block_id[int(block.validation_block_id)] = fold_offset + 1
        fold_reference_weights[fold_offset] += float(block.reference_weight)
        fold_total_areas[fold_offset] += float(block.represented_area_m2)
        fold_block_counts[fold_offset] += 1

    nonreference_blocks = blocks[blocks["reference_weight"] == 0].sort_values(
        "represented_area_m2", ascending=False,
    )
    for block in nonreference_blocks.itertuples(index=False):
        fold_offset = min(
            range(fold_count),
            key=lambda offset: (
                fold_total_areas[offset],
                fold_block_counts[offset],
                offset,
            ),
        )
        fold_by_block_id[int(block.validation_block_id)] = fold_offset + 1
        fold_total_areas[fold_offset] += float(block.represented_area_m2)
        fold_block_counts[fold_offset] += 1

    return fold_by_block_id


def prepare_reference_condition_data(
    sample_table: pd.DataFrame,
    configuration: ReferenceConditionConfiguration,
    predictor_names: tuple[str, ...],
    categorical_predictor_name: str | None,
) -> PreparedReferenceConditionData:
    """Select environmental predictors and prepare spatial validation rows.

    Predictor retention is based on represented-area coverage across the
    area sample. Row usability is then based on the missing fraction among
    retained predictors. Reference-site labels are preserved without deriving
    or changing classes.

    Args:
        sample_table: Sampled rows with predictor values, reference labels,
            sampling-block indices and represented area in ``area_weight_m2``.
        configuration: Coverage, missingness, and spatial-fold settings.
        predictor_names: Ordered predictor columns in the sample table.
        categorical_predictor_name: Predictor column treated as categorical.

    Returns:
        Prepared rows, folds, coverage diagnostics, and predictor names.

    Raises:
        ValueError: If no predictor meets minimum coverage, or a selected
            categorical predictor has insufficient coverage.
    """

    total_represented_area = float(sample_table["area_weight_m2"].sum())
    coverage_records = []
    for predictor_name in predictor_names:
        defined_row_mask = sample_table[predictor_name].notna()
        defined_area_m2 = float(
            sample_table.loc[defined_row_mask, "area_weight_m2"].sum()
        )
        represented_area_coverage = defined_area_m2 / total_represented_area
        coverage_records.append(
            {
                "predictor": predictor_name,
                "predictor_type": (
                    "categorical"
                    if predictor_name == categorical_predictor_name
                    else "continuous"
                ),
                "defined_rows": int(defined_row_mask.sum()),
                "row_coverage": float(defined_row_mask.mean()),
                "defined_area_m2": defined_area_m2,
                "area_coverage": represented_area_coverage,
                "retained": (
                    represented_area_coverage
                    >= configuration.minimum_predictor_coverage
                ),
            }
        )
    predictor_coverage = pd.DataFrame.from_records(coverage_records)
    retained_predictor_names = tuple(
        predictor_coverage.loc[predictor_coverage["retained"], "predictor"]
    )
    excluded_predictor_names = tuple(
        predictor_coverage.loc[~predictor_coverage["retained"], "predictor"]
    )
    if not retained_predictor_names:
        raise ValueError("No predictors meet the minimum coverage.")
    if categorical_predictor_name is not None and categorical_predictor_name not in retained_predictor_names:
        raise ValueError(
            "The categorical predictor did not meet minimum coverage; it is "
            "required by the model contract."
        )

    prepared_table, block_summary = assign_spatial_folds(
        sample_table,
        configuration,
    )
    count_dtype = np.int16 if len(retained_predictor_names) <= np.iinfo(np.int16).max else np.intp
    prepared_table["imputed_predictor_count"] = (
        prepared_table[list(retained_predictor_names)]
        .isna()
        .sum(axis=1)
        .astype(count_dtype)
    )
    prepared_table["missing_predictor_fraction"] = prepared_table[
        "imputed_predictor_count"
    ] / len(retained_predictor_names)
    prepared_table["usable_for_gam"] = (
        prepared_table["missing_predictor_fraction"]
        <= configuration.maximum_row_missing_fraction
    )
    continuous_predictor_names = tuple(
        name for name in retained_predictor_names if name != categorical_predictor_name
    )
    return PreparedReferenceConditionData(
        table=prepared_table,
        block_summary=block_summary,
        predictor_coverage=predictor_coverage,
        retained_predictor_names=retained_predictor_names,
        excluded_predictor_names=excluded_predictor_names,
        continuous_predictor_names=continuous_predictor_names,
        categorical_predictor_name=categorical_predictor_name,
    )


def calculate_imputation_values(
    training_table: pd.DataFrame,
    continuous_predictor_names: Sequence[str],
    categorical_predictor_name: str | None,
    *,
    fit_context: str = "this fit",
) -> dict[str, float]:
    """Learn area-weighted replacements from training rows only.

    Continuous predictors use represented-area weighted medians. A selected categorical
    predictor uses the category representing the largest total training area.

    Args:
        training_table: Rows available to a fold's training model.
        continuous_predictor_names: Continuous columns needing medians.
        categorical_predictor_name: Optional categorical column needing a mode.
        fit_context: Fold or final fit and response names for input errors.

    Returns:
        Replacement value keyed by predictor column.

    Raises:
        ValueError: If a predictor has no finite training value with positive area.
    """

    area_weights = training_table["area_weight_m2"].to_numpy(dtype=np.float64)
    positive_area = np.isfinite(area_weights) & (area_weights > 0)
    predictor_names = habitat_condition.ordered_predictor_names(
        tuple(continuous_predictor_names), categorical_predictor_name,
    )
    imputation_values: dict[str, float] = {}
    for predictor_name in predictor_names:
        predictor_values = training_table[predictor_name].to_numpy(dtype=np.float64)
        usable = positive_area & np.isfinite(predictor_values)
        if not usable.any():
            raise ValueError(
                f"Predictor {predictor_name!r} has no usable reference values in {fit_context}. "
                "Choose reference sites with data for this predictor or remove it."
            )
        if predictor_name == categorical_predictor_name:
            category_areas = (
                training_table.loc[usable]
                .groupby(predictor_name, sort=True)["area_weight_m2"]
                .sum()
            )
            replacement = category_areas.idxmax()
        else:
            replacement = weighted_quantiles(predictor_values, area_weights, [0.5])[0]
        imputation_values[predictor_name] = float(replacement)
    return imputation_values


def weighted_standard_deviation(
    values: np.ndarray,
    weights: np.ndarray,
) -> float:
    """Calculate a represented-area weighted population standard deviation.

    Args:
        values (numpy.ndarray): Numeric response observations.
        weights (numpy.ndarray): Represented-area weight for each observation.

    Returns:
        float: Weighted population standard deviation, or ``NaN`` when no
        finite observation has positive weight.
    """

    numeric_values = np.asarray(values, dtype=np.float64)
    numeric_weights = np.asarray(weights, dtype=np.float64)
    valid = (
        np.isfinite(numeric_values)
        & np.isfinite(numeric_weights)
        & (numeric_weights > 0)
    )
    if not np.any(valid):
        return float("nan")
    values_valid = numeric_values[valid]
    weights_valid = numeric_weights[valid]
    mean_value = float(np.average(values_valid, weights=weights_valid))
    return float(
        np.sqrt(np.average((values_valid - mean_value) ** 2, weights=weights_valid))
    )


def weighted_correlation(
    first_values: np.ndarray,
    second_values: np.ndarray,
    weights: np.ndarray,
) -> float:
    """Calculate a represented-area weighted Pearson correlation.

    Args:
        first_values (numpy.ndarray): First numeric variable.
        second_values (numpy.ndarray): Second numeric variable.
        weights (numpy.ndarray): Represented-area weight for each paired
            observation.

    Returns:
        float: Weighted Pearson correlation, or ``NaN`` when fewer than two
        valid pairs remain or either variable has no weighted variation.
    """

    first = np.asarray(first_values, dtype=np.float64)
    second = np.asarray(second_values, dtype=np.float64)
    numeric_weights = np.asarray(weights, dtype=np.float64)
    valid = (
        np.isfinite(first)
        & np.isfinite(second)
        & np.isfinite(numeric_weights)
        & (numeric_weights > 0)
    )
    if np.count_nonzero(valid) < 2:
        return float("nan")
    first = first[valid]
    second = second[valid]
    numeric_weights = numeric_weights[valid]
    first_centered = first - np.average(first, weights=numeric_weights)
    second_centered = second - np.average(second, weights=numeric_weights)
    covariance = np.average(
        first_centered * second_centered,
        weights=numeric_weights,
    )
    first_variance = np.average(first_centered**2, weights=numeric_weights)
    second_variance = np.average(second_centered**2, weights=numeric_weights)
    if first_variance <= 0 or second_variance <= 0:
        return float("nan")
    return float(covariance / np.sqrt(first_variance * second_variance))


def calculate_regression_metrics(
    observed_values: np.ndarray,
    expected_values: np.ndarray,
    area_weights: np.ndarray,
) -> dict[str, float]:
    """Calculate area-weighted held-out regression diagnostics.

    Args:
        observed_values (numpy.ndarray): Observed ecological response values.
        expected_values (numpy.ndarray): Model-predicted reference values.
        area_weights (numpy.ndarray): Represented-area weight for each pair.

    Returns:
        dict[str, float]: Weighted R2, RMSE, MAE, Spearman correlation, and
        signed bias. Every metric is ``NaN`` when fewer than two valid pairs
        have positive weight.
    """

    observed = np.asarray(observed_values, dtype=np.float64)
    expected = np.asarray(expected_values, dtype=np.float64)
    weights = np.asarray(area_weights, dtype=np.float64)
    valid = (
        np.isfinite(observed)
        & np.isfinite(expected)
        & np.isfinite(weights)
        & (weights > 0)
    )
    if np.count_nonzero(valid) < 2:
        return {metric_name: float("nan") for metric_name in REGRESSION_METRIC_NAMES}
    observed = observed[valid]
    expected = expected[valid]
    weights = weights[valid]
    residuals = observed - expected
    # R2 is undefined for a constant observed response. Scikit-learn otherwise
    # replaces that undefined value with a finite convenience score.
    if np.ptp(observed) > 0:
        weighted_r2 = float(
            r2_score(
                observed,
                expected,
                sample_weight=weights,
                force_finite=False,
            )
        )
    else:
        weighted_r2 = float("nan")
    weighted_rmse = root_mean_squared_error(
        observed,
        expected,
        sample_weight=weights,
    )
    weighted_mae = mean_absolute_error(
        observed,
        expected,
        sample_weight=weights,
    )
    observed_ranks = pd.Series(observed).rank(method="average").to_numpy()
    expected_ranks = pd.Series(expected).rank(method="average").to_numpy()
    return {
        "weighted_r2": weighted_r2,
        "weighted_rmse": float(weighted_rmse),
        "weighted_mae": float(weighted_mae),
        "weighted_spearman": weighted_correlation(
            observed_ranks,
            expected_ranks,
            weights,
        ),
        "weighted_bias": float(np.average(residuals, weights=weights)),
    }


def summarize_response_coverage(
    prepared_table: pd.DataFrame,
    response_names: Sequence[str],
    selected_response_names: Sequence[str],
    configuration: IntegrityConfiguration,
) -> pd.DataFrame:
    """Determine which response bands can support every spatial fold.

    Args:
        prepared_table (pandas.DataFrame): Spatially folded sample with
            reference labels, area weights, and response columns.
        response_names (Sequence[str]): Configured response columns to assess.
        selected_response_names (Sequence[str]): Response columns requested for
            model fitting.
        configuration (IntegrityConfiguration): Coverage, spline, and fold
            requirements used to screen responses.

    Returns:
        pandas.DataFrame: One screening record per response, including coverage,
        variation, fold support, selection state, and fit status.
    """

    selected_response_name_set = set(selected_response_names)
    usable_reference_row_mask = prepared_table["usable_for_gam"] & prepared_table[
        "reference_site"
    ].eq(1)
    usable_reference_area_m2 = float(
        prepared_table.loc[usable_reference_row_mask, "area_weight_m2"].sum()
    )
    coverage_records = []
    for response_name in response_names:
        finite_response_row_mask = np.isfinite(
            pd.to_numeric(prepared_table[response_name], errors="coerce")
        )
        defined_reference_row_mask = (
            usable_reference_row_mask & finite_response_row_mask
        )
        defined_reference_area_m2 = float(
            prepared_table.loc[
                defined_reference_row_mask,
                "area_weight_m2",
            ].sum()
        )
        reference_area_coverage = (
            defined_reference_area_m2 / usable_reference_area_m2
            if usable_reference_area_m2 > 0
            else 0.0
        )
        response_values = prepared_table.loc[
            defined_reference_row_mask,
            response_name,
        ].to_numpy(dtype=np.float64)
        response_weights = prepared_table.loc[
            defined_reference_row_mask, "area_weight_m2"
        ].to_numpy(dtype=np.float64)
        reference_weighted_standard_deviation = weighted_standard_deviation(
            response_values,
            response_weights,
        )
        unique_reference_value_count = int(pd.Series(response_values).nunique())
        fold_training_rows = []
        fold_validation_rows = []
        for spatial_fold in range(1, configuration.fold_count + 1):
            fold_training_rows.append(
                int(
                    np.count_nonzero(
                        defined_reference_row_mask
                        & prepared_table["spatial_fold"].ne(spatial_fold)
                    )
                )
            )
            fold_validation_rows.append(
                int(
                    np.count_nonzero(
                        defined_reference_row_mask
                        & prepared_table["spatial_fold"].eq(spatial_fold)
                    )
                )
            )

        if response_name not in selected_response_name_set:
            status = "not_selected"
        elif not np.any(defined_reference_row_mask):
            status = "no_reference_values"
        elif reference_area_coverage < configuration.minimum_response_coverage:
            status = "insufficient_reference_coverage"
        elif (
            unique_reference_value_count < 2
            or not np.isfinite(reference_weighted_standard_deviation)
            or reference_weighted_standard_deviation <= 0
        ):
            status = "no_reference_variation"
        elif (
            min(fold_training_rows) < configuration.minimum_training_rows
            or min(fold_validation_rows) < 2
        ):
            status = "insufficient_spatial_fold_support"
        else:
            status = "fit"

        coverage_records.append(
            {
                "response": response_name,
                "selected": response_name in selected_response_name_set,
                "status": status,
                "defined_reference_rows": int(
                    np.count_nonzero(defined_reference_row_mask)
                ),
                "usable_reference_rows": int(
                    np.count_nonzero(usable_reference_row_mask)
                ),
                "defined_reference_area_m2": defined_reference_area_m2,
                "usable_reference_area_m2": usable_reference_area_m2,
                "reference_area_coverage": reference_area_coverage,
                "unique_reference_values": unique_reference_value_count,
                "reference_weighted_sd": (
                    reference_weighted_standard_deviation
                ),
                "minimum_fold_training_rows": min(fold_training_rows),
                "minimum_fold_validation_rows": min(fold_validation_rows),
            }
        )
    return pd.DataFrame.from_records(coverage_records)


@dataclass(frozen=True)
class ValidatedResponseModel:
    """A final response model with its spatially held-out predictions and diagnostics.

    Attributes:
        model: Model fitted to all usable reference rows for this response.
        training_table: Reference rows used for that final fit.
        out_of_fold_expected: Predictions made while each row's spatial block
            was held out; unusable rows remain NaN.
        observed_minus_expected: Observed response minus held-out prediction.
        standardized_departure: Those residuals divided by pooled reference RMSE.
        overall_metrics: Area-weighted diagnostics across held-out reference rows.
        fold_metrics: Reference counts, represented area and metrics for each fold.
    """

    model: habitat_condition.FittedResponseModel
    training_table: pd.DataFrame
    out_of_fold_expected: np.ndarray
    observed_minus_expected: np.ndarray
    standardized_departure: np.ndarray
    overall_metrics: dict[str, float]
    fold_metrics: pd.DataFrame


def fit_response_with_spatial_validation(
    prepared_data: PreparedReferenceConditionData,
    response_name: str,
    configuration: IntegrityConfiguration,
    on_fold_complete: Callable[[], None] | None = None,
) -> ValidatedResponseModel:
    """Validate one response across spatial folds, then fit all usable references.

    Imputation is learned from each fold's training rows. Held-out reference
    residuals determine the RMSE used to standardize response departures.

    Args:
        prepared_data: Rows and predictor definitions from
            ``prepare_reference_condition_data``.
        response_name: A response column that passed ``summarize_response_coverage``.
        configuration: Spatial validation and response-model settings.
        on_fold_complete: Optional notification after each validation fold.
            Exceptions propagate, allowing a caller to cancel before further fits.

    Returns:
        Final model, its training rows and held-out predictions and diagnostics.

    Raises:
        ValueError: If the numerical library cannot fit the supplied data.
    """

    _, response = next(
        _fit_validated_responses(
            prepared_data,
            (response_name,),
            configuration,
            on_fold_complete,
        )
    )
    return response


def _fit_validated_responses(
    prepared: PreparedReferenceConditionData,
    response_names: tuple[str, ...],
    configuration: IntegrityConfiguration,
    on_fold_complete: Callable[[], None] | None,
    *, parallel_forest_fit: bool = False,
) -> Iterator[tuple[str, ValidatedResponseModel]]:
    """Validate responses one fold at a time, then yield independent final models.

    Args:
        prepared: One ordered sample table with fixed predictors and area weights.
        response_names: Responses that passed screening; usable references can differ.
        configuration: Shared spatial folds and response-model settings.
        on_fold_complete: Optional per-response held-out fit notification; an
            exception stops the next solver, including within a shared group.
        parallel_forest_fit: Allow two threads to build trees within a single fit.

    Yields:
        Each final response with its own training rows, predictions and metrics.
        Group iteration can differ from presentation order.
    """
    table = prepared.table
    usable = table["usable_for_gam"].to_numpy()
    reference = usable & table["reference_site"].eq(1).to_numpy()
    folds = table["spatial_fold"].to_numpy()
    area_weights = table["area_weight_m2"].to_numpy(dtype=np.float64)
    observed = {
        name: pd.to_numeric(table[name], errors="coerce").to_numpy(dtype=np.float64)
        for name in response_names
    }
    defined_reference = {
        name: reference & np.isfinite(values) for name, values in observed.items()
    }
    expected = {name: np.full(len(table), np.nan) for name in response_names}
    metrics: dict[str, list[dict[str, float]]] = {name: [] for name in response_names}

    for fold in (*range(1, configuration.fold_count + 1), None):
        fit_stage = "the all-reference fit" if fold is None else f"spatial fold {fold}"
        training_candidates = reference if fold is None else reference & (folds != fold)
        assessment = None if fold is None else usable & (folds == fold)
        validation_table = None if assessment is None else table.loc[assessment]
        # Position masks are compared exactly on this particular fold's ordered
        # reference rows. DataFrame index labels need not be unique.
        groups: dict[bytes, list[str]] = {}
        for name in response_names:
            key = np.packbits(defined_reference[name][training_candidates]).tobytes()
            groups.setdefault(key, []).append(name)
        for names in groups.values():
            training_rows = table.loc[training_candidates & defined_reference[names[0]]]
            imputation_values = calculate_imputation_values(
                training_rows,
                prepared.continuous_predictor_names,
                prepared.categorical_predictor_name,
                fit_context=f"{fit_stage} for {', '.join(names)}",
            )
            fits = habitat_condition.fit_responses_on_shared_rows(
                training_rows,
                tuple(names),
                prepared.continuous_predictor_names,
                prepared.categorical_predictor_name,
                imputation_values,
                validation_table=validation_table,
                spline_knot_count=configuration.spline_knot_count,
                ridge_alpha=configuration.ridge_alpha,
                estimator_settings=configuration,
                parallel_forest_fit=parallel_forest_fit,
            )
            for name, model, fold_predictions in fits:
                if assessment is None:
                    all_reference_rows = defined_reference[name]
                    overall = calculate_regression_metrics(
                        observed[name][all_reference_rows],
                        expected[name][all_reference_rows],
                        area_weights[all_reference_rows],
                    )
                    rmse = overall["weighted_rmse"]
                    residual = observed[name] - expected[name]
                    yield name, ValidatedResponseModel(
                        model=model,
                        training_table=(
                            training_rows.copy() if len(names) > 1 else training_rows
                        ),
                        out_of_fold_expected=expected[name],
                        observed_minus_expected=residual,
                        standardized_departure=(
                            residual / rmse
                            if rmse > 0
                            else np.full_like(residual, np.nan)
                        ),
                        overall_metrics=overall,
                        fold_metrics=pd.DataFrame.from_records(metrics[name]),
                    )
                else:
                    assert fold_predictions is not None
                    expected[name][assessment] = fold_predictions
                    # Membership in the held-out reference set stays response-specific,
                    # even when every training row outside this fold matched.
                    held_out_reference = assessment & defined_reference[name]
                    weights = area_weights[held_out_reference]
                    metrics[name].append(
                        {
                            "spatial_fold": fold,
                            "training_reference_rows": len(training_rows),
                            "validation_reference_rows": int(
                                np.count_nonzero(held_out_reference)
                            ),
                            "validation_reference_area_m2": float(weights.sum()),
                            **calculate_regression_metrics(
                                observed[name][held_out_reference],
                                expected[name][held_out_reference],
                                weights,
                            ),
                        }
                    )
                    if on_fold_complete is not None:
                        on_fold_complete()


@dataclass(frozen=True)
class DistanceCalibrationData:
    """Joint reference observations needed to change the distance weights.

    Attributes:
        reference_rows: Retained predictors, area and actual validation fold
            for each joint reference pixel, including incomplete environments.
        response_errors: Held-out raw response errors in the same row order.
        categorical_predictor_name: Exact-match landform column, if selected.
    """

    reference_rows: pd.DataFrame
    response_errors: pd.DataFrame
    categorical_predictor_name: str | None


@dataclass(frozen=True)
class FittedHabitatCondition:
    """Response models and reference departures fitted from one area sample.

    Use the models and reference distribution together for raster prediction.
    The remaining fields describe the samples, screening and validation behind
    that fit; no files or CLI-specific metadata are created.

    Attributes:
        prepared_data: Sample rows, spatial folds and predictor coverage.
        predictor_names: Retained continuous predictors followed by the categorical
            predictor, in the order required by the fitted response models.
        response_coverage: Screening diagnostics for every requested response.
        responses: Fitted responses keyed by name, in requested order with rejected
            responses omitted. Each includes held-out predictions and fit metrics.
        reference_distribution: Area-weighted distribution of complete reference
            departures, with response columns in the same order as ``responses``.
        environmental_applicability: Nearest-reference index and holdout diagnostics.
        distance_calibration: Joint observations for recalculating those distances.
        maximum_predictor_missing_fraction: Pixel eligibility cutoff used for this
            fit. Fits created before this setting was recorded have no stored cutoff.
    """

    prepared_data: PreparedReferenceConditionData
    predictor_names: tuple[str, ...]
    response_coverage: pd.DataFrame
    responses: dict[str, ValidatedResponseModel]
    reference_distribution: habitat_condition.ReferenceDepartureDistribution
    environmental_applicability: EnvironmentalApplicability
    distance_calibration: DistanceCalibrationData
    maximum_predictor_missing_fraction: float | None = None


def validate_distance_weights(
    predictor_names: tuple[str, ...], categorical_predictor_name: str | None,
    predictor_distance_weights: dict[str, float] | None,
) -> None:
    """Check distance multipliers against the original selection before screening.

    Args:
        predictor_names: Selected predictors, including any excluded for low coverage.
        categorical_predictor_name: Exact-match landform column, if selected.
        predictor_distance_weights: Continuous multipliers, with omitted names set to one.

    Raises:
        ValueError: If a multiplier is nonpositive, nonfinite or targets a name
            outside the selected continuous predictors.
    """
    for name, weight in (predictor_distance_weights or {}).items():
        if name not in predictor_names or name == categorical_predictor_name:
            raise ValueError(f"Distance weights require a selected continuous predictor: {name}.")
        if not np.isfinite(weight) or weight <= 0:
            raise ValueError(f"Distance weight for {name} must be positive and finite.")


def fit_environmental_applicability(
    joint_reference_rows: pd.DataFrame, predictor_names: tuple[str, ...],
    categorical_predictor_name: str | None, response_errors: pd.DataFrame,
    predictor_distance_weights: dict[str, float] | None = None,
) -> EnvironmentalApplicability:
    """Calibrate distances on the selected spatial folds and summarize raw errors in response units.

    Rows are the joint score's reference calibration set in the same order as
    response_errors. Predictor names follow raster order (optional landform last).
    Incomplete environmental records cannot serve as measured analogues. Optional
    predictor_distance_weights multiply standardized continuous predictors by name.
    """
    predictors = joint_reference_rows.loc[:, predictor_names].to_numpy(dtype=np.float64)
    area = joint_reference_rows["area_weight_m2"].to_numpy(dtype=np.float64)
    folds = joint_reference_rows["spatial_fold"].to_numpy()
    complete = np.isfinite(predictors).all(axis=1)
    has_landform = categorical_predictor_name is not None
    weight_by_name = predictor_distance_weights or {}
    continuous_weights = np.array([weight_by_name.get(name, 1.0) for name in predictor_names
                                   if name != categorical_predictor_name])
    distances = np.full(len(predictors), np.nan)
    for fold in np.unique(folds[complete]):
        training = complete & (folds != fold)
        held_out = complete & (folds == fold)
        if training.any():
            lookup = ReferenceEnvironments.fit(predictors[training], area[training], has_landform, continuous_weights)
            distances[held_out] = lookup.distances(predictors[held_out])

    comparable = np.isfinite(distances)
    summaries = []
    if comparable.any():
        q1, q2, q3 = weighted_quantiles(
            distances[comparable], area[comparable], [.25, .5, .75],
        ).tolist()
        quarters = np.searchsorted([q1, q2, q3], distances)
        absolute_errors = np.abs(response_errors.to_numpy(dtype=np.float64))
        for quarter in range(4):
            rows = comparable & (quarters == quarter)
            mean_errors = {}
            if rows.any():
                means = np.average(absolute_errors[rows], axis=0, weights=area[rows])
                mean_errors = dict(zip(response_errors.columns, means.tolist()))
            summaries.append({
                "quarter": quarter + 1, "reference_pixels": int(rows.sum()),
                "area_m2": float(area[rows].sum()), "mean_absolute_error": mean_errors,
            })
    reference = None
    if complete.any():
        reference = ReferenceEnvironments.fit(predictors[complete], area[complete], has_landform, continuous_weights)
    return EnvironmentalApplicability(reference, {
        "predictor_distance_weights": dict(zip(
            (name for name in predictor_names if name != categorical_predictor_name), continuous_weights.tolist(),
        )),
        "joint_reference_pixels": len(predictors),
        "complete_environment_pixels": int(complete.sum()),
        "comparable_holdout_pixels": int(comparable.sum()),
        "comparable_holdout_area_m2": float(area[comparable].sum()),
        "novel_holdout_pixels": int(np.isposinf(distances).sum()),
        "unknown_holdout_pixels": int(np.isnan(distances).sum()),
        "error_by_distance_quarter": summaries,
    })


def _validation_designs(
    prepared: PreparedReferenceConditionData,
    configuration: IntegrityConfiguration,
    local_validation_pixel_size_meters: float | None,
) -> Iterator[tuple[PreparedReferenceConditionData, IntegrityConfiguration]]:
    """Choose spatial block widths and fold counts to test on the measured references.

    Args:
        prepared: Original regional blocks and predictor-screened sample.
        configuration: Regional block width and minimum training size.
        local_validation_pixel_size_meters: Longest input pixel side, or None for
            fixed regional validation. Local grids use the sampled row and column.

    Yields:
        The configured design first. For spread-out sites, also try fewer
        whole regional holdouts before splitting blocks. For a compact area
        straddling a regional boundary, keep the existing local patch design.
        Raster patches start at the top-left reference extent and halve down
        to one pixel. Each design is paired with its screening configuration.
    """
    yield prepared, configuration
    if local_validation_pixel_size_meters is None:
        return
    table = prepared.table
    reference = table.loc[table["usable_for_gam"] & table["reference_site"].eq(1)]
    if len(reference) < configuration.minimum_training_rows + 2:
        return
    regional = reference[["validation_block_column", "validation_block_row"]]
    if (regional.max() - regional.min()).max() > 1:
        maximum_folds = min(configuration.fold_count - 1, reference["validation_block_id"].nunique())
        for fold_count in range(maximum_folds, 1, -1):
            yield prepared, replace(configuration, fold_count=fold_count)
    pixels = reference[["row", "column"]]
    origin = pixels.min()
    # A local block must be smaller than the regional width and split the sites.
    regional_width_pixels = configuration.validation_block_size_meters / local_validation_pixel_size_meters
    largest = min(
        int((pixels.max() - origin).max()),
        int(np.ceil(regional_width_pixels)) - 1,
    )
    columns = table["column"] - origin["column"]
    rows = table["row"] - origin["row"]
    for exponent in reversed(range(max(0, largest).bit_length())):
        width = 1 << exponent
        grouped, blocks = _group_validation_blocks(table, columns // width, rows // width)
        yield replace(
            prepared, table=grouped, block_summary=blocks, local_validation_block_pixels=width,
        ), configuration


def _screen_reference_folds(
    prepared: PreparedReferenceConditionData,
    response_names: tuple[str, ...],
    configuration: IntegrityConfiguration,
    local_validation_pixel_size_meters: float | None,
) -> tuple[PreparedReferenceConditionData, pd.DataFrame]:
    """Find a shared spatial holdout design supported by the sampled measurements.

    Args:
        prepared: Sampled predictors and original area-balanced block assignments.
        response_names: Requested responses in fitting order.
        configuration: Required fold count, block width and screening thresholds.
        local_validation_pixel_size_meters: Input pixel size when local spatial
            validation is allowed, or None for fixed regional folds.

    Returns:
        The original design and coverage whenever any response can be fitted.
        If every response fails, retry spatially rejected responses in order of
        measured reference rows. Prefer the first supported regional arrangement.
        Local validation uses the largest supported patch size and at most the
        requested number of folds. Screen all responses on the selected design.

    Raises:
        ValueError: If no response passes screening on a supported design.
    """
    table = prepared.table
    coverage = summarize_response_coverage(
        table, response_names, response_names, configuration,
    )
    if coverage["status"].eq("fit").any():
        return prepared, coverage

    spatial = coverage.loc[coverage["status"].eq("insufficient_spatial_fold_support")]
    candidates = spatial.sort_values(
        "defined_reference_rows", ascending=False, kind="stable",
    )["response"].tolist()
    support_detail = ""
    if candidates:
        references = table.loc[table["usable_for_gam"] & table["reference_site"].eq(1)]
        values = pd.to_numeric(references[candidates[0]], errors="coerce")
        measured = references.loc[np.isfinite(values)]
        count = measured["validation_block_id"].nunique()
        support_detail = (
            f"For {candidates[0]}, the model found {len(measured)} usable reference "
            f"pixels in {count} spatial {'block' if count == 1 else 'blocks'} "
            f"({configuration.validation_block_size_meters / 1000:g} km wide). "
        )
        groups = (
            f"Each of the {configuration.fold_count} validation groups"
            if local_validation_pixel_size_meters is None else "Each held-out group"
        )
        support_detail += (
            f"{groups} needs at least 2 measured reference pixels and at least "
            f"{configuration.minimum_training_rows} outside it for training. "
            "Include more reference pixels with measurements in different patches. "
        )
        for design, fold_configuration in _validation_designs(
            prepared, configuration, local_validation_pixel_size_meters,
        ):
            supported = _try_measured_folds(design, candidates, response_names, fold_configuration)
            if supported is not None:
                return supported
    elif local_validation_pixel_size_meters is not None:
        support_detail = (
            "The selected responses need more measured coverage or variation at the "
            "reference sites. Include reference pixels with different observed values. "
        )
    reasons = ", ".join(
        f"{row.response}={row.status}" for row in coverage.itertuples(index=False)
    )
    raise ValueError(f"{support_detail}None of the requested responses can be fit: {reasons}")


def _try_measured_folds(
    design: PreparedReferenceConditionData,
    candidates: list[str],
    response_names: tuple[str, ...],
    configuration: IntegrityConfiguration,
) -> tuple[PreparedReferenceConditionData, pd.DataFrame] | None:
    """Find a common set of whole-block holdouts supported by measured reference pixels.

    Args:
        design: Sample and summary on the current regional or local block grid.
        candidates: Spatially rejected responses in descending measurement count.
        response_names: All responses to screen on a successful design.
        configuration: Requested folds and numerical screening requirements.

    Returns:
        Assigned sample and coverage, or None if these blocks cannot support a fit.
        Regional groups balance represented area. Local groups balance the number
        of measured pixels while fitting and calibration retain the original weights.
    """
    table, blocks = design.table, design.block_summary
    reference = table.loc[table["usable_for_gam"] & table["reference_site"].eq(1)]
    block_ids = blocks["validation_block_id"]
    for name in candidates:
        values = pd.to_numeric(reference[name], errors="coerce")
        measured = reference.loc[np.isfinite(values)]
        groups = measured.groupby("validation_block_id")["area_weight_m2"]
        fold_count = configuration.fold_count
        if design.local_validation_block_pixels is None:
            weights = groups.sum()
        else:
            weights = groups.size()
            fold_count = min(fold_count, len(weights), len(measured) // 2)
        if fold_count < 2 or len(weights) < fold_count:
            continue
        fold_by_block = _balance_spatial_folds(blocks, block_ids.map(weights).fillna(0), fold_count)
        fit_configuration = replace(configuration, fold_count=fold_count)
        validation_reference = reference.assign(
            spatial_fold=reference["validation_block_id"].map(fold_by_block)
        )
        candidate = summarize_response_coverage(
            validation_reference, (name,), (name,), fit_configuration,
        )
        if candidate["status"].iat[0] != "fit":
            continue
        assigned = replace(
            design,
            table=table.assign(
                spatial_fold=table["validation_block_id"].map(fold_by_block).astype(np.int16),
            ),
            block_summary=blocks.assign(spatial_fold=block_ids.map(fold_by_block).astype(np.int16)),
        )
        return assigned, summarize_response_coverage(
            assigned.table, response_names, response_names, fit_configuration,
        )
    return None


def fit_habitat_condition(
    sample_table: pd.DataFrame,
    configuration: IntegrityConfiguration,
    *,
    predictor_names: tuple[str, ...],
    categorical_predictor_name: str | None,
    response_names: tuple[str, ...],
    covariance_shrinkage: float,
    predictor_distance_weights: dict[str, float] | None = None,
    progress: Callable[[str, int, int], None] | None = None,
    local_validation_pixel_size_meters: float | None = None,
    parallel_forest_fit: bool = False,
) -> FittedHabitatCondition:
    """Fit response models and their reference departure distribution from samples.

    Screen the requested responses and fit them on one shared set of spatial
    folds. If all responses fail the original assignment, measured reference
    area can rebalance whole blocks at the requested validation scale. A caller
    supplying a raster pixel size also permits fewer regional holdouts for
    separated sites and smaller raster patches when needed. The resulting
    diagnostics describe prediction at the supported spatial scale.
    Calibrate the combined departure distribution from reference rows with finite
    held-out standardized residuals for every fitted response. Background rows
    influence predictor coverage but never train a response or its distribution.

    Args:
        sample_table: Rows from the prepared sampler, with named finite-or-NaN
            input values, sampling-block indices, binary ``reference_site`` labels
            and positive finite ``area_weight_m2``. The table is not modified.
        configuration: Scientific settings supplied by the model preset, with the
            same contracts used by preparation, screening and spatial fitting.
        predictor_names: Nonempty unique predictor columns present in the sample,
            including the categorical predictor. Caller owns role selection.
        categorical_predictor_name: Optional predictor treated as categorical.
        response_names: Nonempty unique response columns to try, in desired order.
            Responses failing scientific screening are reported and omitted.
        covariance_shrinkage: Preset fraction strictly between zero and one used
            to shrink reference covariance toward its diagonal before inversion.
        predictor_distance_weights: Positive finite multipliers for standardized continuous
            predictors in the distance diagnostic. Omitted predictors have weight one.
        progress: Optional phase/completed/total callback. Preparation and
            calibration each report 0 then 1. Fitting counts each validation fold
            and final all-reference fit. Exceptions propagate, allowing the caller
            to cancel between fits. Each fit finishes before its callback.
        parallel_forest_fit: Allow two threads for random forest construction
            when the caller has allocated two CPUs. Predictions remain serial
            across trees, including when scoring validation folds.
        local_validation_pixel_size_meters: Longest side of an input raster cell
            in meters. Supply it and the sampled raster row and column to allow
            fewer regional groups or smaller patches when validation fails. None keeps
            the configured regional validation design.

    Returns:
        Fitted responses, ordered predictors, reference distribution and diagnostics
        ready for the existing raster-window prediction function.

    Raises:
        ValueError: If local validation lacks a positive pixel size or raster
            row and column, predictor coverage is insufficient, a predictor has no
            usable reference training values, no response can be fit,
            a fitted response has nonpositive or nonfinite reference RMSE, or
            complete reference departures cannot support calibration.
        numpy.linalg.LinAlgError: If the reference covariance cannot be inverted.
    """

    validate_distance_weights(predictor_names, categorical_predictor_name, predictor_distance_weights)
    if local_validation_pixel_size_meters is not None and (
        not np.isfinite(local_validation_pixel_size_meters)
        or local_validation_pixel_size_meters <= 0
        or not {"row", "column"}.issubset(sample_table.columns)
    ):
        raise ValueError(
            "Local validation requires raster row and column and a positive finite pixel size."
        )
    if progress is not None:
        progress("Preparing model samples", 0, 1)
    prepared = prepare_reference_condition_data(
        sample_table, configuration, predictor_names, categorical_predictor_name,
    )
    prepared, coverage = _screen_reference_folds(
        prepared, response_names, configuration, local_validation_pixel_size_meters,
    )
    fit_configuration = replace(configuration, fold_count=int(prepared.table["spatial_fold"].max()))
    fitted_names = tuple(coverage.loc[coverage["status"].eq("fit"), "response"])
    if progress is not None:
        progress("Preparing model samples", 1, 1)

    completed_fits = 0
    total_fits = len(fitted_names) * (fit_configuration.fold_count + 1)

    def report_completed_fit() -> None:
        """Count one completed validation fold or final all-reference fit.

        The caller's progress callback may raise to cancel further calculation.
        """
        nonlocal completed_fits
        completed_fits += 1
        if progress is not None:
            progress("Fitting response models", completed_fits, total_fits)

    if progress is not None:
        progress("Fitting response models", 0, total_fits)
    by_name: dict[str, ValidatedResponseModel] = {}
    for name, fitted in _fit_validated_responses(
        prepared, fitted_names, fit_configuration, report_completed_fit,
        parallel_forest_fit=parallel_forest_fit,
    ):
        reference_rmse = fitted.overall_metrics["weighted_rmse"]
        if not np.isfinite(reference_rmse) or reference_rmse <= 0:
            raise ValueError(
                f"{name} has invalid cross-validated reference RMSE {reference_rmse}."
            )
        by_name[name] = fitted
        report_completed_fit()
    responses = {name: by_name[name] for name in fitted_names}

    if progress is not None:
        progress("Calibrating reference departures", 0, 1)
    departures = np.column_stack([
        fitted.standardized_departure for fitted in responses.values()
    ])
    complete_reference = (
        prepared.table["reference_site"].eq(1).to_numpy()
        & np.isfinite(departures).all(axis=1)
    )
    distribution = habitat_condition.fit_reference_departure_distribution(
        departures[complete_reference],
        prepared.table.loc[complete_reference, "area_weight_m2"].to_numpy(dtype=np.float64),
        covariance_shrinkage,
    )
    predictor_order = habitat_condition.ordered_predictor_names(
        prepared.continuous_predictor_names, categorical_predictor_name,
    )
    distance_calibration = DistanceCalibrationData(
        prepared.table.loc[
            complete_reference, [*predictor_order, "area_weight_m2", "spatial_fold"]
        ].reset_index(drop=True),
        pd.DataFrame({
            name: model.observed_minus_expected[complete_reference] for name, model in responses.items()
        }),
        categorical_predictor_name,
    )
    applicability = fit_environmental_applicability(
        distance_calibration.reference_rows, predictor_order, categorical_predictor_name,
        distance_calibration.response_errors, predictor_distance_weights,
    )
    if progress is not None:
        progress("Calibrating reference departures", 1, 1)
    return FittedHabitatCondition(
        prepared_data=prepared,
        predictor_names=predictor_order,
        response_coverage=coverage,
        responses=responses,
        reference_distribution=distribution,
        maximum_predictor_missing_fraction=configuration.maximum_row_missing_fraction,
        environmental_applicability=applicability,
        distance_calibration=distance_calibration,
    )
