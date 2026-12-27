"""Fit expected responses and measure departures from reference-site conditions."""

from __future__ import annotations

from collections.abc import Iterator
from copy import deepcopy
from dataclasses import dataclass
import pickle
from typing import TYPE_CHECKING, NotRequired, TypedDict

import numpy as np
import pandas as pd
from scipy import linalg
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.preprocessing import OneHotEncoder, SplineTransformer

from .environmental_applicability import EnvironmentalApplicability, distance_window
from .estimator_settings import EstimatorSettings

if TYPE_CHECKING:
    from xgboost import XGBRegressor


FLOAT_NODATA = -9999.0
STATUS_NODATA = 255
STATUS_OUTSIDE_TARGET = 0
STATUS_INSUFFICIENT_PREDICTORS = 1
STATUS_PREDICTED = 2


def inference_status_encoding(predictor_count: int) -> tuple[str, int]:
    """Choose a GeoTIFF integer type with a NoData value outside 0..predictor_count."""
    for dtype in ("uint8", "uint16", "uint32"):
        nodata = np.iinfo(dtype).max
        if predictor_count < nodata:
            return dtype, nodata
    # -1 is exactly representable in GDAL metadata for stacks beyond uint32.
    return "int64", -1


class FittedResponseModel(TypedDict):
    """Predictor definitions and fitted estimators needed to predict one response.

    Attributes:
        family: Configured regression family. Older ridge bundles omit this key.
        continuous_predictor_names: Ordered continuous predictor columns.
        categorical_predictor_name: Optional column represented by one-hot categories.
        imputation_values: Training-derived replacements for missing predictors.
        preprocessor: Fitted continuous and categorical transformations.
        regressor: Fitted area-weighted response regressor.
    """

    continuous_predictor_names: tuple[str, ...]
    categorical_predictor_name: str | None
    imputation_values: dict[str, float]
    preprocessor: ColumnTransformer
    regressor: Ridge | Lasso | RandomForestRegressor | XGBRegressor
    family: NotRequired[str]


def ordered_predictor_names(
    continuous_predictor_names: tuple[str, ...], categorical_predictor_name: str | None,
) -> tuple[str, ...]:
    """Return columns in the order used to fit and apply a response model.

    Args:
        continuous_predictor_names: Columns represented by spline terms.
        categorical_predictor_name: Optional column represented by category indicators.

    Returns:
        Continuous columns followed by the category column when selected.
    """
    if categorical_predictor_name is None:
        return continuous_predictor_names
    return (*continuous_predictor_names, categorical_predictor_name)


def fit_response_model(
    training_table: pd.DataFrame,
    response_name: str,
    continuous_predictor_names: tuple[str, ...],
    categorical_predictor_name: str | None,
    imputation_values: dict[str, float],
    *,
    spline_knot_count: int,
    ridge_alpha: float,
    estimator_settings: EstimatorSettings = EstimatorSettings(),
) -> FittedResponseModel:
    """Fit an area-weighted regression for one response.

    Args:
        training_table: Selected reference rows containing predictor columns,
            a finite response, and positive represented areas in ``area_weight_m2``.
        response_name: Column to predict from the environmental predictors.
        continuous_predictor_names: Columns used as raw values by trees and
            as independent cubic splines by ridge and lasso.
        categorical_predictor_name: Optional column represented by one-hot categories.
        imputation_values: Training-derived replacement for each predictor.
        spline_knot_count: Number of knots for each continuous predictor.
        ridge_alpha: L2 regularization strength. Area weights are normalized
            to a mean of one before fitting.
        estimator_settings: Regression family and lasso penalty.

    Returns:
        Predictor definitions and fitted estimators for ``predict_expected_response``.

    Raises:
        ValueError: If scikit-learn cannot fit the supplied data or settings.
    """

    _, model, _ = next(
        fit_responses_on_shared_rows(
            training_table,
            (response_name,),
            continuous_predictor_names,
            categorical_predictor_name,
            imputation_values,
            validation_table=None,
            spline_knot_count=spline_knot_count,
            ridge_alpha=ridge_alpha,
            estimator_settings=estimator_settings,
        )
    )
    return model


@dataclass(frozen=True)
class _WeightedRidgeDesign:
    """Centered predictors and their penalized cross-product for identical training rows.

    Attributes:
        means: Weighted column means for recovering each model's intercept.
        root_weights: Square roots of the normalized observation weights.
        weighted: Centered and weighted training predictors.
        product: Weighted predictor cross-product with the Ridge penalty applied.
    """

    means: np.ndarray
    root_weights: np.ndarray
    weighted: np.ndarray
    product: np.ndarray

    @classmethod
    def prepare(cls, design: np.ndarray, weights: np.ndarray, alpha: float) -> _WeightedRidgeDesign:
        """Prepare the dense Ridge system shared within one response group.

        Args:
            design: Dense float64 predictor matrix.
            weights: Positive area weights in training order.
            alpha: Common positive Ridge penalty.

        Returns:
            Predictors and the linear system used for the individual solves.
        """
        means = np.average(design, axis=0, weights=weights)
        root_weights = np.sqrt(weights)
        weighted = (design - means) * root_weights[:, None]
        product = weighted.T @ weighted
        product.flat[::len(means) + 1] += alpha
        return cls(means, root_weights, weighted, product)

    def fit_response(self, values: np.ndarray, weights: np.ndarray, alpha: float) -> Ridge:
        """Solve one weighted response with the same operations as dense Ridge.

        Args:
            values: Single response in training row order.
            weights: Normalized observation weights used to prepare this system.
            alpha: Penalty already included in the shared cross-product.

        Returns:
            An independent fitted estimator for the response.

        Raises:
            np.linalg.LinAlgError: If the system needs the ordinary Ridge fallback.
        """
        mean = np.average(values, axis=0, weights=weights)
        target = (values - mean) * self.root_weights
        # A matrix of several right-hand sides changes floating-point reductions.
        rhs = self.weighted.T @ target[:, None]
        coefficients = linalg.solve(
            self.product.copy(), rhs, assume_a="pos", overwrite_a=True,
        ).ravel()
        estimator = Ridge(alpha=alpha)
        estimator.n_features_in_ = len(self.means)
        estimator.n_iter_ = None
        estimator.solver_ = "cholesky"
        estimator.coef_ = coefficients
        estimator.intercept_ = mean - self.means @ coefficients
        return estimator


def fit_responses_on_shared_rows(
    training_table: pd.DataFrame,
    response_names: tuple[str, ...],
    continuous_predictor_names: tuple[str, ...],
    categorical_predictor_name: str | None,
    imputation_values: dict[str, float],
    *,
    validation_table: pd.DataFrame | None,
    spline_knot_count: int,
    ridge_alpha: float,
    estimator_settings: EstimatorSettings = EstimatorSettings(),
    parallel_forest_fit: bool = False,
) -> Iterator[tuple[str, FittedResponseModel, np.ndarray | None]]:
    """Fit independent weighted regressions sharing one training and validation design.

    Responses with identical training rows can reuse the weighted predictor
    cross-product for dense Ridge. Keep separate solves and use the ordinary
    estimator for single responses, wide designs and singular systems.

    Args:
        training_table: Identical ordered reference rows, including positive
            area weights and finite observations for every named response.
        response_names: Responses to solve, in caller order.
        continuous_predictor_names: Ordered continuous predictor columns.
        categorical_predictor_name: Optional predictor represented by category indicators.
        imputation_values: Predictor replacements learned only on these training rows.
        validation_table: Identical ordered held-out predictor rows, or None for
            final models that will predict other data later.
        spline_knot_count: Number of knots per continuous predictor.
        ridge_alpha: Regularization of each separate Ridge solver.
        estimator_settings: Regression family and lasso penalty.
        parallel_forest_fit: Permit two tree construction threads when two
            CPUs are available. Small fits avoid the scheduling overhead.

    Yields:
        A response name, its fitted model and optional held-out predictions.
        Only the current group's design matrices are retained between yields.

    Raises:
        ValueError: If scikit-learn cannot fit or score the supplied data.
    """
    predictor_names = ordered_predictor_names(continuous_predictor_names, categorical_predictor_name)
    imputed_predictors = training_table.loc[:, predictor_names].fillna(
        imputation_values
    )
    if estimator_settings.uses_splines:
        continuous_transform = (
            "continuous_splines",
            SplineTransformer(
                n_knots=spline_knot_count,
                degree=3,
                knots="quantile",
                extrapolation="linear",
                include_bias=False,
            ),
            list(continuous_predictor_names),
        )
    else:
        continuous_transform = ("continuous", "passthrough", list(continuous_predictor_names))
    preprocessor = ColumnTransformer(
        transformers=[
            continuous_transform,
            (
                "landform_categories",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    dtype=np.float64,
                ),
                [] if categorical_predictor_name is None else [categorical_predictor_name],
            ),
        ],
        sparse_threshold=0.0,
    )
    design_matrix = preprocessor.fit_transform(imputed_predictors)
    represented_areas = training_table["area_weight_m2"].to_numpy(dtype=np.float64)
    fitting_weights = represented_areas * len(training_table) / represented_areas.sum()
    validation_design = None
    shared_ridge = None
    if (
        estimator_settings.family == "ridge" and len(response_names) > 1
        and design_matrix.dtype == np.float64 and design_matrix.shape[0] >= design_matrix.shape[1]
        and np.isfinite(ridge_alpha) and ridge_alpha > 0
    ):
        shared_ridge = _WeightedRidgeDesign.prepare(design_matrix, fitting_weights, ridge_alpha)
    for index, response_name in enumerate(response_names):
        values = training_table[response_name].to_numpy(dtype=np.float64)
        if shared_ridge is not None:
            try:
                regressor = shared_ridge.fit_response(values, fitting_weights, ridge_alpha)
            except np.linalg.LinAlgError:
                # Let Ridge select its own fallback for this and subsequent responses.
                shared_ridge = None
        if shared_ridge is None:
            regressor = _make_regressor(estimator_settings, ridge_alpha)
            # Tree construction is independent. Keep prediction in original tree
            # order for both the validation rows and every subsequent raster window.
            if (
                parallel_forest_fit and isinstance(regressor, RandomForestRegressor)
                and len(training_table) >= 500
            ):
                regressor.n_jobs = 2
            regressor.fit(design_matrix, values, sample_weight=fitting_weights)
            if isinstance(regressor, RandomForestRegressor):
                regressor.n_jobs = 1
        if index + 1 == len(response_names):
            # A singleton needs no training matrix while scoring held-out rows.
            del design_matrix
            del shared_ridge
        model: FittedResponseModel = {
            "family": estimator_settings.family,
            "continuous_predictor_names": continuous_predictor_names,
            "categorical_predictor_name": categorical_predictor_name,
            "imputation_values": imputation_values.copy(),
            "preprocessor": (
                deepcopy(preprocessor)
                if validation_table is None and index
                else preprocessor
            ),
            "regressor": regressor,
        }
        expected = None
        if validation_table is not None:
            if validation_design is None:
                validation_design = _transform_predictors(model, validation_table)
            expected = np.asarray(regressor.predict(validation_design))
        yield response_name, model, expected


def _make_regressor(
    settings: EstimatorSettings, ridge_alpha: float,
) -> Ridge | Lasso | RandomForestRegressor | XGBRegressor:
    """Build an independent estimator for a response and training fold."""
    if settings.family == "ridge":
        return Ridge(alpha=ridge_alpha)
    if settings.family == "lasso":
        return Lasso(alpha=settings.lasso_alpha, max_iter=10_000)
    if settings.family == "random_forest":
        return RandomForestRegressor(n_estimators=100, random_state=0, n_jobs=1)

    try:
        from xgboost import XGBRegressor
    except ModuleNotFoundError as error:
        if error.name != "xgboost":
            raise
        raise ModuleNotFoundError(
            "The xgboost model family requires XGBoost. Install the project's "
            "xgboost extra or its CLI requirements."
        ) from error
    return XGBRegressor(
        objective="reg:squarederror", tree_method="hist", n_estimators=100,
        random_state=0, n_jobs=1,
    )


def predict_expected_response(
    fitted_model: FittedResponseModel,
    predictor_table: pd.DataFrame,
) -> np.ndarray:
    """Predict expected responses using the fitted preprocessing and regression.

    Args:
        fitted_model: Numerical model returned by ``fit_response_model``; CLI
            artifacts contain the same fields alongside their report metadata.
        predictor_table (pandas.DataFrame): Rows containing every predictor
            named by the fitted model.

    Returns:
        numpy.ndarray: Expected reference-condition response for each input row.
    """

    design_matrix = _transform_predictors(fitted_model, predictor_table)
    return np.asarray(fitted_model["regressor"].predict(design_matrix))


def _transform_predictors(
    fitted_model: FittedResponseModel, predictor_table: pd.DataFrame,
) -> np.ndarray:
    """Build the dense predictor matrix expected by a fitted response regressor.

    Args:
        fitted_model: Source of the ordered columns, replacements for missing
            predictors, and fitted continuous and category transformations.
        predictor_table: Predictor values for the rows to score.

    Returns:
        Transformed predictors in fitted feature order, one row per input row.
    """
    continuous_predictor_names = fitted_model["continuous_predictor_names"]
    categorical_predictor_name = fitted_model["categorical_predictor_name"]
    predictor_names = ordered_predictor_names(continuous_predictor_names, categorical_predictor_name)
    imputed_predictor_table = predictor_table.loc[:, predictor_names].fillna(
        fitted_model["imputation_values"]
    )
    return fitted_model["preprocessor"].transform(imputed_predictor_table)


def _index_spline_values(values: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Index a repeated raw predictor for reuse across fits in one window.

    Args:
        values: One continuous predictor in pixel order, before imputation.

    Returns:
        Distinct values and their row indices, or the original values and
        None when the column has too few repeats to benefit from indexing.
    """
    # Sample before sorting a whole band. Keep an index only when it
    # eliminates at least half the evaluations for this column.
    if np.unique(values[:1024]).size < 768:
        distinct, indices = np.unique(values, return_inverse=True)
        if len(distinct) <= len(values) // 2:
            return distinct, indices
    return values, None


def _raster_design(
    model: FittedResponseModel, table: pd.DataFrame,
    columns: dict[str, tuple[np.ndarray, np.ndarray | None]],
) -> np.ndarray:
    """Evaluate fitted splines once per repeated value in a large raster window.

    Args:
        model: Response group representative with its own knots and imputation.
        table: Usable pixels in prediction order.
        columns: Raw values and row indices shared only within this window.
            Populated on first use, before any fit-specific imputation.

    Returns:
        The same dense design as the fitted column transformer. Keep the
        ordinary transform for layouts where a different memory order could
        change floating-point reductions in the regressor.
    """
    names = model["continuous_predictor_names"]
    category = model["categorical_predictor_name"]
    if (
        len(table) < 4096 or category is None or not names
        or not isinstance(model["regressor"], (Ridge, Lasso))
        or not all(dtype == np.float64 for dtype in table.dtypes)
    ):
        return _transform_predictors(model, table)
    transformers = model["preprocessor"].named_transformers_
    splines = transformers["continuous_splines"]
    encoder = transformers["landform_categories"]
    if len(encoder.categories_[0]) < 2:
        return _transform_predictors(model, table)

    # Extrapolation needs the full transformer. Sample the window before
    # indexing it so a heavily extrapolated fit can skip that cost.
    probe = table.iloc[::len(table) // 256]
    beyond = np.zeros(len(probe), dtype=bool)
    for name, spline in zip(names, splines.bsplines_, strict=True):
        sample = probe[name].to_numpy()
        beyond |= (sample < spline.t[spline.k]) | (sample > spline.t[-spline.k - 1])
    if np.count_nonzero(beyond) > len(probe) // 3:
        return _transform_predictors(model, table)

    for name in names:
        if name not in columns:
            columns[name] = _index_spline_values(table[name].to_numpy())
    if all(columns[name][1] is None for name in names):
        return _transform_predictors(model, table)

    # Multiple one-hot columns make the combined float64 design C-contiguous.
    # Keep the full matrix and the original per-response predict calls.
    fills = model["imputation_values"]
    categories = encoder.transform(table[[category]].fillna(fills))
    width = splines.n_features_out_ // len(names)
    design = np.empty((len(table), splines.n_features_out_ + categories.shape[1]))
    design[:, splines.n_features_out_:] = categories
    outside = np.zeros(len(table), dtype=bool)
    for i, (name, spline) in enumerate(zip(names, splines.bsplines_, strict=True)):
        values, indices = columns[name]
        filled = np.where(np.isnan(values), fills.get(name, np.nan), values)
        # The fitted transformer omits the final basis column (include_bias=False).
        # Let it handle linear extrapolation itself for any out-of-knot rows.
        basis = spline(filled, extrapolate=False)[:, :-1]
        block = design[:, i * width:(i + 1) * width]
        block[:] = basis if indices is None else basis[indices]
        outside |= np.isnan(block[:, 0])
    # Avoid holding a second full design when many pixels need extrapolation.
    outside_rows = np.flatnonzero(outside)
    for start in range(0, len(outside_rows), 4096):
        rows = outside_rows[start:start + 4096]
        design[rows] = _transform_predictors(model, table.iloc[rows])
    return design


class RasterResponseModels:
    """Fitted responses grouped for repeated prediction over raster windows.

    Prepare this once while the models are fixed, before iterating over windows.
    Only model references and response offsets are retained between predictions.

    Attributes:
        response_count: Number of bands in the original response order.
    """

    def __init__(self, models: tuple[FittedResponseModel, ...]) -> None:
        """Group models with identical predictor selection, imputation and fitted state.

        Args:
            models: Fitted or loaded responses in output band order.
        """
        self._models = models
        self.response_count = len(models)
        if len(models) == 1:
            self._groups = ((0,),)
            return
        groups: dict[
            tuple[tuple[str, ...], str | None, frozenset[tuple[str, float]], bytes],
            list[int],
        ] = {}
        for offset, model in enumerate(models):
            # Compare the complete fitted transformer, including learned knots,
            # categories and feature order. Serialized bytes stay local to this
            # setup call. Different representations conservatively stay separate.
            key = (
                tuple(model["continuous_predictor_names"]), model["categorical_predictor_name"],
                frozenset(model["imputation_values"].items()),
                pickle.dumps(model["preprocessor"], protocol=5),
            )
            groups.setdefault(key, []).append(offset)
        self._groups = tuple(tuple(offsets) for offsets in groups.values())

    def predict_responses(self, predictor_table: pd.DataFrame) -> Iterator[tuple[int, np.ndarray]]:
        """Predict each band in order within its group of identical transformations.

        Args:
            predictor_table: Usable cells from one raster window.

        Yields:
            Original response offset and unrounded predictions in input row order.
        """
        columns: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
        for offsets in self._groups:
            design_matrix = _raster_design(self._models[offsets[0]], predictor_table, columns)
            for offset in offsets:
                predictions = self._models[offset]["regressor"].predict(design_matrix)
                yield offset, np.asarray(predictions)
            del design_matrix


@dataclass(frozen=True)
class ReferenceDepartureDistribution:
    """Reference distribution used to convert response vectors into percentiles.

    Attributes:
        reference_mean_vector: Area-weighted reference mean standardized-
            departure vector.
        reference_covariance_matrix: Area-weighted reference covariance before
            stabilization.
        stabilized_reference_covariance_matrix: Reference covariance after
            diagonal shrinkage.
        reference_precision_matrix: Inverse of the stabilized reference
            covariance matrix.
        sorted_reference_distances: Ascending Mahalanobis distances for complete
            reference rows.
        cumulative_reference_area_fractions: Cumulative represented-area
            fractions corresponding to the sorted distances.
        covariance_condition_number: Condition number before stabilization.
        stabilized_covariance_condition_number: Condition number after
            stabilization.
    """

    reference_mean_vector: np.ndarray
    reference_covariance_matrix: np.ndarray
    stabilized_reference_covariance_matrix: np.ndarray
    reference_precision_matrix: np.ndarray
    sorted_reference_distances: np.ndarray
    cumulative_reference_area_fractions: np.ndarray
    covariance_condition_number: float
    stabilized_covariance_condition_number: float

    def calculate_mahalanobis_distances(
        self,
        standardized_departures: np.ndarray,
    ) -> np.ndarray:
        """Calculate covariance-aware distance for complete response vectors.

        Args:
            standardized_departures: Matrix with one pixel per row and one
                standardized ecological-response departure per column.

        Returns:
            Mahalanobis distance for every input row.
        """

        centered_standardized_departures = (
            np.asarray(standardized_departures, dtype=np.float64)
            - self.reference_mean_vector
        )
        squared_distances = np.einsum(
            "ij,jk,ik->i",
            centered_standardized_departures,
            self.reference_precision_matrix,
            centered_standardized_departures,
        )
        return np.sqrt(np.maximum(squared_distances, 0.0))

    def calculate_reference_departure_percentiles(
        self,
        mahalanobis_distances: np.ndarray,
    ) -> np.ndarray:
        """Evaluate distances against the area-weighted reference distribution.

        Args:
            mahalanobis_distances: Mahalanobis distances to transform.

        Returns:
            Area-weighted empirical reference percentiles on the 0–1 scale,
            including all reference distances equal to each input distance.
        """

        mahalanobis_distance_array = np.asarray(
            mahalanobis_distances,
            dtype=np.float64,
        )
        insertion_offsets = np.searchsorted(
            self.sorted_reference_distances,
            mahalanobis_distance_array,
            side="right",
        )
        reference_departure_percentiles = np.zeros(
            mahalanobis_distance_array.shape,
            dtype=np.float64,
        )
        has_reference_at_or_below = insertion_offsets > 0
        reference_departure_percentiles[has_reference_at_or_below] = (
            self.cumulative_reference_area_fractions[
                insertion_offsets[has_reference_at_or_below] - 1
            ]
        )
        return reference_departure_percentiles


def fit_reference_departure_distribution(
    complete_reference_departures: np.ndarray,
    complete_reference_area_weights: np.ndarray,
    covariance_shrinkage: float,
) -> ReferenceDepartureDistribution:
    """Fit weighted covariance and an empirical distribution of reference distances.

    Args:
        complete_reference_departures: Finite out-of-fold standardized residuals,
            with one selected reference row per row and one response per column.
        complete_reference_area_weights: Positive finite represented area for
            each selected reference row, in the same order.
        covariance_shrinkage: Fraction strictly between zero and one that shrinks
            the population covariance toward its diagonal before inversion.

    Returns:
        Weighted reference mean, covariance, precision and distance distribution.

    Raises:
        ValueError: If there are not more reference rows than responses, or a
            response has no positive finite reference variance.
        numpy.linalg.LinAlgError: If the stabilized covariance cannot be inverted.
    """

    if len(complete_reference_departures) <= complete_reference_departures.shape[1]:
        raise ValueError(
            "Reference departure calibration requires more complete reference "
            "rows than fitted responses."
        )

    complete_reference_area_m2 = float(complete_reference_area_weights.sum())
    reference_mean_vector = np.average(
        complete_reference_departures,
        axis=0,
        weights=complete_reference_area_weights,
    )
    centered_reference_departures = (
        complete_reference_departures - reference_mean_vector
    )
    reference_covariance_matrix = (
        (
            centered_reference_departures
            * complete_reference_area_weights[:, np.newaxis]
        ).T
        @ centered_reference_departures
        / complete_reference_area_m2
    )
    reference_variances = np.diag(reference_covariance_matrix)
    if not np.isfinite(reference_variances).all() or np.any(
        reference_variances <= 0
    ):
        raise ValueError(
            "Every fitted response must have positive finite reference variance."
        )

    # Shrinking only off-diagonal covariance preserves each response's reference
    # variance while preventing near-duplicate responses from destabilizing inversion.
    stabilized_reference_covariance_matrix = (
        (1.0 - covariance_shrinkage) * reference_covariance_matrix
        + covariance_shrinkage * np.diag(reference_variances)
    )
    reference_precision_matrix = np.linalg.inv(
        stabilized_reference_covariance_matrix
    )
    squared_reference_distances = np.einsum(
        "ij,jk,ik->i",
        centered_reference_departures,
        reference_precision_matrix,
        centered_reference_departures,
    )
    reference_distances = np.sqrt(np.maximum(squared_reference_distances, 0.0))
    reference_distance_sort_order = np.argsort(reference_distances, kind="stable")
    sorted_reference_distances = reference_distances[reference_distance_sort_order]
    cumulative_reference_area_fractions = np.cumsum(
        complete_reference_area_weights[reference_distance_sort_order]
    ) / complete_reference_area_m2
    cumulative_reference_area_fractions[-1] = 1.0

    return ReferenceDepartureDistribution(
        reference_mean_vector=reference_mean_vector,
        reference_covariance_matrix=reference_covariance_matrix,
        stabilized_reference_covariance_matrix=(
            stabilized_reference_covariance_matrix
        ),
        reference_precision_matrix=reference_precision_matrix,
        sorted_reference_distances=sorted_reference_distances,
        cumulative_reference_area_fractions=cumulative_reference_area_fractions,
        covariance_condition_number=float(
            np.linalg.cond(reference_covariance_matrix)
        ),
        stabilized_covariance_condition_number=float(
            np.linalg.cond(stabilized_reference_covariance_matrix)
        ),
    )


@dataclass(frozen=True)
class RasterWindowPrediction:
    """Expected responses, departures and pixel status for one raster window.

    Attributes:
        expected_reference: Float32 expected values, ordered as the response
            models, with shape (responses, rows, columns).
        observed_minus_expected: Float32 observed-minus-expected values in the
            same order and shape. Missing observations remain FLOAT_NODATA.
        standardized_deviation: Float32 departures divided by each response's
            cross-validated reference RMSE, with the same order and shape.
        departure_percentile: Float32 (rows, columns) departure-distance
            percentiles against the reference distribution; higher means farther
            from reference conditions. Reference pixels and incomplete response
            vectors remain FLOAT_NODATA.
        inference_status: Integer (2, rows, columns) array: prediction status, then
            missing-predictor count. Status is NoData outside the AOI,
            STATUS_OUTSIDE_TARGET outside assessment, STATUS_INSUFFICIENT_PREDICTORS
            when missingness exceeds the allowed fraction, or STATUS_PREDICTED.
            Missing counts are NoData outside assessment. The type and NoData
            value come from ``inference_status_encoding``. All other
            uncalculated float outputs use FLOAT_NODATA.
        environmental_distance: One float band with nearest reference predictor distance.
            Reference pixels and pixels without a comparable reference have FLOAT_NODATA.
    """

    expected_reference: np.ndarray
    observed_minus_expected: np.ndarray
    standardized_deviation: np.ndarray
    departure_percentile: np.ndarray
    inference_status: np.ndarray
    environmental_distance: np.ndarray


def predict_raster_window(
    predictor_values: np.ndarray,
    observed_responses: np.ndarray,
    *,
    predictor_names: tuple[str, ...],
    response_names: tuple[str, ...],
    response_models: tuple[FittedResponseModel, ...] | RasterResponseModels,
    reference_rmses: tuple[float, ...],
    reference_distribution: ReferenceDepartureDistribution,
    environmental_applicability: EnvironmentalApplicability | None = None,
    aoi_pixel_mask: np.ndarray,
    reference_pixel_mask: np.ndarray,
    assessment_pixel_mask: np.ndarray | None,
    maximum_predictor_missing_fraction: float,
) -> RasterWindowPrediction:
    """Predict reference conditions and score observed departures in one window.

    Use this after reading aligned inputs and preparing their boolean masks.
    Without an assessment mask, the target is AOI pixels with at least one valid
    predictor. Otherwise, the target is the AOI intersected with that mask.
    Allowed missing predictors are imputed by each fitted response model.
    Predictions require no observed response; departures require that response,
    and percentiles require all responses and exclude reference pixels.

    Args:
        predictor_values: Float64 (predictors, rows, columns) array containing
            finite values or NaN for missing data, ordered as predictor_names.
        observed_responses: Float64 (responses, rows, columns) array containing
            finite values or NaN for missing data, ordered as response_models.
        predictor_names: Ordered predictor columns shared by the fitted models.
        response_names: Response labels in model order, used in prediction errors.
        response_models: Fitted numerical models in reference distribution order.
            For repeated windows, pass RasterResponseModels prepared once for this fit.
        reference_rmses: Positive, finite cross-validated reference RMSEs in
            response order, established by the fitting or model-loading caller.
        reference_distribution: Fitted distance and empirical percentile model.
        environmental_applicability: Reference predictor lookup for the distance raster.
            Older calibrations yield unknown support throughout the assessment.
        aoi_pixel_mask: Boolean mask selecting the exact analysis area.
        reference_pixel_mask: Boolean mask identifying valid reference pixels
            inside that area. Their combined percentiles are left as NoData.
        assessment_pixel_mask: Optional boolean mask selecting assessment pixels.
            All input arrays and masks share the caller's window shape.
        maximum_predictor_missing_fraction: Training limit on the fraction of
            missing predictors allowed for prediction.

    Returns:
        Expected responses, departures, reference percentiles and status arrays.
        Expected values are rounded to float32 before subtraction; standardized
        departures are rounded to float32 before distance calculation.

    Raises:
        RuntimeError: If a fitted model produces a nonfinite prediction.
    """

    model_groups = (
        response_models if isinstance(response_models, RasterResponseModels)
        else RasterResponseModels(response_models)
    )
    predictor_count = len(predictor_names)
    window_shape = aoi_pixel_mask.shape
    predictor_value_validity = ~np.isnan(predictor_values)
    response_value_validity = ~np.isnan(observed_responses)
    missing_predictor_counts = np.count_nonzero(
        ~predictor_value_validity,
        axis=0,
    )
    if assessment_pixel_mask is None:
        target_pixel_mask = aoi_pixel_mask & np.any(
            predictor_value_validity,
            axis=0,
        )
    else:
        target_pixel_mask = aoi_pixel_mask & assessment_pixel_mask
    usable_pixel_mask = target_pixel_mask & (
        missing_predictor_counts / predictor_count
        <= maximum_predictor_missing_fraction
    )
    complete_response_pixel_mask = usable_pixel_mask & np.all(
        response_value_validity,
        axis=0,
    )

    expected_output = np.full(
        (model_groups.response_count, *window_shape),
        FLOAT_NODATA,
        dtype=np.float32,
    )
    deviation_output = np.full_like(expected_output, FLOAT_NODATA)
    standardized_output = np.full_like(expected_output, FLOAT_NODATA)
    percentile_output = np.full(
        window_shape,
        FLOAT_NODATA,
        dtype=np.float32,
    )
    status_dtype, status_nodata = inference_status_encoding(predictor_count)
    status_output = np.full(
        window_shape,
        status_nodata,
        dtype=status_dtype,
    )
    status_output[aoi_pixel_mask] = STATUS_OUTSIDE_TARGET
    status_output[target_pixel_mask] = STATUS_INSUFFICIENT_PREDICTORS
    status_output[usable_pixel_mask] = STATUS_PREDICTED
    imputation_output = np.full(
        window_shape,
        status_nodata,
        dtype=status_dtype,
    )
    imputation_output[target_pixel_mask] = missing_predictor_counts[
        target_pixel_mask
    ]

    usable_pixel_mask_flat = usable_pixel_mask.ravel()
    if np.any(usable_pixel_mask_flat):
        predictor_table = pd.DataFrame(
            predictor_values.reshape(predictor_count, -1).T[
                usable_pixel_mask_flat
            ],
            columns=predictor_names,
        )
        for response_model_offset, expected_reference_values in (
            model_groups.predict_responses(predictor_table)
        ):
            if not np.isfinite(expected_reference_values).all():
                raise RuntimeError(
                    f"{response_names[response_model_offset]} produced a "
                    "nonfinite prediction."
                )
            expected_output_flat = expected_output[
                response_model_offset
            ].ravel()
            expected_output_flat[usable_pixel_mask_flat] = (
                expected_reference_values.astype(np.float32)
            )
            observed_values = observed_responses[response_model_offset].ravel()
            deviation_pixel_mask = (
                usable_pixel_mask_flat
                & response_value_validity[response_model_offset].ravel()
            )
            deviation_values = (
                observed_values[deviation_pixel_mask]
                - expected_output_flat[deviation_pixel_mask]
            )
            standardized_values = (
                deviation_values / reference_rmses[response_model_offset]
            )
            deviation_output[response_model_offset].ravel()[
                deviation_pixel_mask
            ] = deviation_values.astype(np.float32)
            standardized_output[response_model_offset].ravel()[
                deviation_pixel_mask
            ] = standardized_values.astype(np.float32)

    complete_non_reference_pixel_mask = (
        complete_response_pixel_mask & ~reference_pixel_mask
    )
    standardized_departure_vectors = standardized_output[
        :, complete_non_reference_pixel_mask
    ].T.astype(np.float64)
    mahalanobis_distances = (
        reference_distribution.calculate_mahalanobis_distances(
            standardized_departure_vectors
        )
    )
    departure_percentiles = (
        reference_distribution.calculate_reference_departure_percentiles(
            mahalanobis_distances
        )
    )
    percentile_output[complete_non_reference_pixel_mask] = (
        departure_percentiles.astype(np.float32)
    )
    return RasterWindowPrediction(
        expected_reference=expected_output,
        observed_minus_expected=deviation_output,
        standardized_deviation=standardized_output,
        departure_percentile=percentile_output,
        inference_status=np.stack([status_output, imputation_output]),
        environmental_distance=distance_window(
            environmental_applicability, predictor_values,
            aoi_pixel_mask & ~reference_pixel_mask if assessment_pixel_mask is None
            else target_pixel_mask & ~reference_pixel_mask, FLOAT_NODATA,
        ),
    )
