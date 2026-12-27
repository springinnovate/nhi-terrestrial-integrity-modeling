"""Run Habitat condition from aligned local rasters and write its result maps."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass, replace
from functools import partial
import math
from numbers import Integral
from pathlib import Path
import shutil
from typing import NamedTuple

import numpy as np
import rasterio
from rasterio.features import geometry_mask, geometry_window
from rasterio.windows import Window, transform as window_transform
from shapely.geometry import MultiPolygon, Polygon, mapping

from .environmental_applicability import BAND_NAMES, EnvironmentalApplicability, raster_tags
from .habitat_condition import (
    FLOAT_NODATA, STATUS_OUTSIDE_TARGET, FittedResponseModel, RasterResponseModels, RasterWindowPrediction,
    ReferenceDepartureDistribution, inference_status_encoding, predict_raster_window,
)
from .habitat_training import (
    DistanceCalibrationData, FittedHabitatCondition, IntegrityConfiguration,
    fit_environmental_applicability, fit_habitat_condition, validate_distance_weights,
)
from .prepared_rasters import PreparedRasterReader, RasterBand, open_prepared_rasters
from .prepared_sampling import sample_prepared_rasters


@dataclass(frozen=True)
class CalibratedHabitatFit:
    """Everything needed to predict and score the originally selected raster stack.

    The source names identify the original selection before screening. The fitted
    names give the canonical predictor order and the response order shared by the
    models, held-out error scales and reference distribution. Each response model
    includes its learned imputation, preprocessing and regression. Treat these
    objects as read-only. Only the joint reference predictors, represented areas,
    folds and raw response errors are retained for distance weight edits.
    """

    source_predictor_names: tuple[str, ...]
    source_response_names: tuple[str, ...]
    predictor_names: tuple[str, ...]
    response_names: tuple[str, ...]
    response_models: tuple[FittedResponseModel, ...]
    reference_rmses: tuple[float, ...]
    reference_distribution: ReferenceDepartureDistribution
    maximum_predictor_missing_fraction: float
    environmental_applicability: EnvironmentalApplicability
    distance_calibration: DistanceCalibrationData

    @classmethod
    def from_fitted(
        cls, fitted: FittedHabitatCondition, *,
        maximum_predictor_missing_fraction: float | None = None,
    ) -> CalibratedHabitatFit:
        """Extract raster prediction state from a completed scientific fit.

        Args:
            fitted: Completed response models and joint reference calibration.
            maximum_predictor_missing_fraction: Original missingness cutoff
                when the fit has no recorded value.

        Returns:
            Prediction state and the joint observations used for distance edits.

        Raises:
            ValueError: If the cutoff is missing, invalid or inconsistent.
        """
        cutoff = fitted.maximum_predictor_missing_fraction
        if cutoff is None:
            cutoff = maximum_predictor_missing_fraction
        elif (
            maximum_predictor_missing_fraction is not None
            and maximum_predictor_missing_fraction != cutoff
        ):
            raise ValueError("The missing-predictor cutoff differs from the fitted setting.")
        if cutoff is None or not 0 <= cutoff <= 1:
            raise ValueError("Provide the original missing-predictor cutoff between 0 and 1.")
        return cls(
            source_predictor_names=tuple(fitted.prepared_data.predictor_coverage["predictor"]),
            source_response_names=tuple(fitted.response_coverage["response"]),
            predictor_names=fitted.predictor_names,
            response_names=tuple(fitted.responses),
            response_models=tuple(response.model for response in fitted.responses.values()),
            reference_rmses=tuple(
                response.overall_metrics["weighted_rmse"] for response in fitted.responses.values()
            ),
            reference_distribution=fitted.reference_distribution,
            maximum_predictor_missing_fraction=cutoff,
            environmental_applicability=fitted.environmental_applicability,
            distance_calibration=fitted.distance_calibration,
        )

    def with_distance_weights(
        self, predictor_distance_weights: dict[str, float] | None,
    ) -> CalibratedHabitatFit:
        """Recalculate environmental distances and validation for a new set of weights.

        Use only when the fitted sources, training settings and scientific
        revision still match. The caller owns that check and the saved fit.

        Args:
            predictor_distance_weights: Positive finite multipliers for selected
                continuous predictors. Omitted predictors revert to one.

        Returns:
            A calibration sharing the original response models and departure
            distribution, or this instance if all effective weights are unchanged.

        Raises:
            ValueError: If any multiplier or predictor name is invalid.
        """
        data = self.distance_calibration
        validate_distance_weights(
            self.source_predictor_names, data.categorical_predictor_name, predictor_distance_weights,
        )
        weights = predictor_distance_weights or {}
        current = self.environmental_applicability.validation["predictor_distance_weights"]
        if all(weights.get(name, 1.) == weight for name, weight in current.items()):
            return self
        applicability = fit_environmental_applicability(
            data.reference_rows, self.predictor_names, data.categorical_predictor_name,
            data.response_errors, weights,
        )
        return replace(self, environmental_applicability=applicability)


class HabitatConditionMaps(NamedTuple):
    """Map paths. The original five positional entries can still be unpacked."""

    reference_similarity: Path
    expected_reference: Path
    observed_minus_expected: Path
    standardized_deviation: Path
    inference_status: Path

    @property
    def environmental_distance(self) -> Path:
        """Path to the nearest-reference predictor distance GeoTIFF."""
        return self.reference_similarity.with_name("environmental_distance.tif")


@dataclass(frozen=True)
class HabitatConditionRun:
    """Completed Habitat condition maps and the fit used to calculate them.

    All rasters share the source-aligned AOI crop. Float rasters use float32/-9999.
    The status raster uses uint8/255 for up to 254 fitted predictors and widens
    according to ``inference_status_encoding``. Response bands follow ``fitted.responses``.

    Attributes:
        fitted: Existing sample, coverage, validation and calibration diagnostics,
            together with the fitted response models. No model files are written.
        reference_similarity: Single-band 0–1 GeoTIFF; higher is more reference-like.
            Reference pixels and incomplete response vectors remain NoData.
        expected_reference: Expected responses, with one band per fitted response.
        observed_minus_expected: Observed-minus-expected response values.
        standardized_deviation: Departures divided by held-out reference RMSE.
        inference_status: Two bands: prediction status and missing-predictor count.
            Status is 0 outside assessment, 1 for insufficient predictors, 2 for
            predicted pixels, and the raster's NoData outside the AOI. Missing
            counts are NoData outside assessment.
    """

    fitted: FittedHabitatCondition
    reference_similarity: Path
    expected_reference: Path
    observed_minus_expected: Path
    standardized_deviation: Path
    inference_status: Path

    @property
    def environmental_distance(self) -> Path:
        """Path to the nearest-reference predictor distance GeoTIFF."""
        return self.reference_similarity.with_name("environmental_distance.tif")


def run_habitat_condition(
    predictor_bands: Sequence[RasterBand],
    response_bands: Sequence[RasterBand],
    reference_mask: RasterBand,
    aoi: Polygon | MultiPolygon,
    output_directory: Path,
    configuration: IntegrityConfiguration,
    *,
    categorical_predictor_name: str | None = None,
    predictor_distance_weights: dict[str, float] | None = None,
    samples_per_class_per_block: int,
    random_seed: int,
    tile_size_pixels: int,
    window_size_pixels: int,
    covariance_shrinkage: float,
    tile_origin: tuple[float, float] = (0, 0),
    assessment_mask: RasterBand | None = None,
    prediction_aoi_mask: RasterBand | None = None,
    progress: Callable[[str, int, int], None] | None = None,
    output_compression_threads: int = 1,
    prediction_workers: int = 1,
    allow_local_validation: bool = False,
) -> HabitatConditionRun:
    """Fit reference-site responses and write Habitat condition maps for an AOI.

    Sample and fit afresh through the existing model functions, then predict and
    write one window at a time. Reference similarity is one minus the existing
    departure percentile only where that percentile is defined. Reference pixels
    keep their diagnostic predictions but receive no similarity score.

    Args:
        predictor_bands: Nonempty named predictor selection, including at most one
            categorical predictor. Names must be unique across both band roles.
        response_bands: Nonempty named response selection in requested fit order.
            Responses rejected by scientific screening remain in fit diagnostics.
        reference_mask: Binary reference band aligned with the data; one marks
            reference sites. Only reference pixels inside the AOI train the model.
        aoi: Valid, nonempty polygon or multipolygon in EPSG:6933.
        output_directory: New directory whose parent exists. Existing directories
            are never overwritten. The runner owns these outputs until success.
        configuration: Valid model-preset fitting settings, including sampling-block
            width and the maximum predictor missing fraction used for prediction.
        categorical_predictor_name: Name of the categorical predictor, or None to fit continuous predictors alone.
        predictor_distance_weights: Positive finite distance multipliers for named continuous
            predictors after standardization. Omitted weights default to one.
        samples_per_class_per_block: Positive reference/background sampling cap.
        random_seed: Seed for the existing deterministic pixel selector.
        tile_size_pixels: Positive virtual sampling tile width; preserve the CLI's
            tile size and origin when comparing identical source grids.
        window_size_pixels: Positive maximum prediction window width and height.
        covariance_shrinkage: Preset fraction strictly between zero and one.
        tile_origin: Finite EPSG:6933 anchor for sampling tile addresses.
        assessment_mask: Optional binary target mask, aligned by the reader using
            nearest resampling. It limits prediction, never sample selection.
        prediction_aoi_mask: Optional aligned binary raster of the supplied AOI's
            pixel-center membership. Prediction reads one for inside and zero for
            outside. Sampling and the output crop still use the original polygon.
        progress: Optional phase/completed/total callback passed through sampling
            and fitting. Prediction counts every output-grid window, including empty
            windows. Raising cancels the run and removes its output files.
        output_compression_threads: Use 1 (default) when the job has one CPU or
            shares an unspecified allocation. Pass 2 when the caller grants this
            job capacity for parallel lossless TIFF compression. This setting
            applies to all six output writers.
        prediction_workers: Use 1 (default) for serial calculation or 2 for a
            job with two CPUs and one inner BLAS thread. Larger random forests
            can use both CPUs to build trees before window prediction starts.
            The calling thread reads inputs, writes rasters and reports progress
            in window order.
        allow_local_validation: When the requested regional folds lack support,
            allow fewer whole regional holdouts for separated sites or smaller
            raster patches. The fitted block summary records the actual folds.
            For a smaller patch, the fit also records its side in raster pixels.

    Returns:
        Six completed GeoTIFF maps and the fitted result. The output grid
        is the AOI's pixel bounding rectangle clipped to the source. Exact polygon
        masking leaves pixels outside the AOI as NoData. Inputs must remain unchanged
        during the call; their grids and metadata are admitted once by the reader.

    Raises:
        ValueError: If band roles, window size or output compression threads are
            invalid, or the reader, sampler or fitter rejects the inputs or fit.
        FileExistsError: If the output directory already exists.
        OSError: If output creation or cleanup fails.
        RasterioError: If a source or output raster cannot be opened, read or written.
        RuntimeError: If a fitted model produces a nonfinite prediction.
        numpy.linalg.LinAlgError: If reference covariance cannot be inverted.
    """
    predictor_names = tuple(band.name for band in predictor_bands)
    response_names = tuple(band.name for band in response_bands)
    if not predictor_names or not response_names:
        raise ValueError("Select at least one predictor and one response.")
    if categorical_predictor_name is not None and categorical_predictor_name not in predictor_names:
        raise ValueError("Select the categorical band among the predictors.")
    with _open_map_inputs(
        (*predictor_bands, *response_bands), reference_mask, assessment_mask, prediction_aoi_mask, aoi,
        output_directory, window_size_pixels, output_compression_threads, prediction_workers,
    ) as reader:
        samples = sample_prepared_rasters(
            reader, aoi, block_size_meters=configuration.sampling_block_size_meters,
            samples_per_class_per_block=samples_per_class_per_block,
            random_seed=random_seed, tile_size_pixels=tile_size_pixels,
            tile_origin=tile_origin, progress=progress,
        )
        fitted = fit_habitat_condition(
            samples, configuration, predictor_names=predictor_names,
            categorical_predictor_name=categorical_predictor_name, predictor_distance_weights=predictor_distance_weights,
            response_names=response_names, covariance_shrinkage=covariance_shrinkage,
            progress=progress,
            parallel_forest_fit=prediction_workers == 2,
            local_validation_pixel_size_meters=(
                max(math.hypot(reader.transform.a, reader.transform.d),
                    math.hypot(reader.transform.b, reader.transform.e))
                if allow_local_validation else None
            ),
        )
        maps = _write_calibrated_maps(
            CalibratedHabitatFit.from_fitted(fitted), reader, aoi, output_directory,
            window_size_pixels, output_compression_threads, prediction_workers, progress,
        )
        return HabitatConditionRun(fitted, *maps)


def apply_habitat_condition(
    calibration: CalibratedHabitatFit,
    predictor_bands: Sequence[RasterBand],
    response_bands: Sequence[RasterBand],
    reference_mask: RasterBand,
    aoi: Polygon | MultiPolygon,
    output_directory: Path,
    *,
    window_size_pixels: int,
    assessment_mask: RasterBand | None = None,
    prediction_aoi_mask: RasterBand | None = None,
    progress: Callable[[str, int, int], None] | None = None,
    output_compression_threads: int = 1,
    prediction_workers: int = 1,
) -> HabitatConditionMaps:
    """Write the maps using the calibration from a previous fit.

    Supply the same ordered predictor and response selections used for fitting,
    including any bands the model screened out. Only the assessment mask and
    output settings may change. The caller is responsible for matching input
    revisions, grid, AOI, reference sites, sampling settings and scientific
    version to the original run. Names and their order are checked here; the
    raster reader enforces the same alignment contract as for a fresh run.

    Output directory ownership, cancellation and raster encodings follow
    run_habitat_condition. Progress reports prediction windows. The calibrated
    models, held-out error scales and reference distribution are reused directly.
    prediction_workers uses the same one- or two-worker budget as a fresh run.
    An optional prediction_aoi_mask supplies the same polygon's pixel-center
    membership on the full source grid, as in run_habitat_condition.
    """
    if tuple(band.name for band in predictor_bands) != calibration.source_predictor_names:
        raise ValueError("Predictor bands must match the names and order selected for the fit.")
    if tuple(band.name for band in response_bands) != calibration.source_response_names:
        raise ValueError("Response bands must match the names and order selected for the fit.")
    with _open_map_inputs(
        (*predictor_bands, *response_bands), reference_mask, assessment_mask, prediction_aoi_mask, aoi,
        output_directory, window_size_pixels, output_compression_threads, prediction_workers,
    ) as reader:
        return _write_calibrated_maps(
            calibration, reader, aoi, output_directory,
            window_size_pixels, output_compression_threads, prediction_workers, progress,
        )


@contextmanager
def _open_map_inputs(
    bands: Sequence[RasterBand], reference_mask: RasterBand, assessment_mask: RasterBand | None,
    prediction_aoi_mask: RasterBand | None, aoi: Polygon | MultiPolygon, output_directory: Path,
    window_size_pixels: int, output_compression_threads: int, prediction_workers: int,
) -> Iterator[PreparedRasterReader]:
    """Open the prepared inputs and own a new output directory until all maps succeed."""
    if window_size_pixels <= 0:
        raise ValueError("Prediction window size must be positive.")
    if not isinstance(output_compression_threads, Integral) or output_compression_threads not in (1, 2):
        raise ValueError("Output compression threads must be 1 or 2.")
    if aoi.is_empty or not aoi.is_valid:
        raise ValueError("The AOI must be a valid, nonempty polygon.")
    if (isinstance(prediction_workers, bool) or not isinstance(prediction_workers, Integral)
            or prediction_workers not in (1, 2)):
        raise ValueError("Prediction workers must be 1 or 2.")
    output_directory.mkdir()
    try:
        with open_prepared_rasters(
            bands, reference_mask, assessment_mask, prediction_aoi_mask=prediction_aoi_mask,
        ) as reader:
            yield reader
    except BaseException:
        shutil.rmtree(output_directory)
        raise


class _OutputWindow(NamedTuple):
    """Locate a write in the cropped maps, including status-only windows.

    Attributes:
        destination: Window in output coordinates.
        outside_assessment: Area membership when every area pixel is outside
            assessment. None for ordinary predictions and empty areas.
    """

    destination: Window
    outside_assessment: np.ndarray | None = None


_WindowCalculation = Callable[[], RasterWindowPrediction]


def _predict_windows(
    windows: Iterator[tuple[_OutputWindow, _WindowCalculation | None]], workers: int,
) -> Iterator[tuple[_OutputWindow, RasterWindowPrediction | None]]:
    """Return each result in raster order with at most two numerical jobs in flight.

    Args:
        windows: Inputs read on the caller's thread. An empty area or an
            empty assessment carries no numerical calculation.
        workers: One or two numerical workers.

    Yields:
        Output windows and their predictions, or None when no calculation
        was needed. Closing the iterator joins workers before raster cleanup.
    """
    if workers == 1:
        for window, calculate in windows:
            yield window, None if calculate is None else calculate()
        return

    pending = deque()
    executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="habitat-window")
    try:
        for window, calculate in windows:
            pending.append((window, None if calculate is None else executor.submit(calculate)))
            if len(pending) == workers:
                ready_window, future = pending.popleft()
                yield ready_window, None if future is None else future.result()
        for ready_window, future in pending:
            yield ready_window, None if future is None else future.result()
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


def _write_calibrated_maps(
    calibration: CalibratedHabitatFit, reader: PreparedRasterReader,
    aoi: Polygon | MultiPolygon, output_directory: Path, window_size_pixels: int,
    output_compression_threads: int, prediction_workers: int,
    progress: Callable[[str, int, int], None] | None,
) -> HabitatConditionMaps:
    """Apply a fit in source-aligned windows and write all six maps in order.

    Args:
        calibration: Fitted responses, preprocessing and reference distributions.
        reader: Admitted open raster stack and masks.
        aoi: Projected area defining the output crop and pixel membership.
        output_directory: New directory owned by the calling runner.
        window_size_pixels: Maximum side of each prediction window.
        output_compression_threads: Compression threads for each TIFF writer.
        prediction_workers: One or two concurrent numerical jobs.
        progress: Optional callback counting every output window, including
            empty areas and windows excluded by the assessment mask.

    Returns:
        Paths to the completed maps.

    Raises:
        RasterioError: If an input read or output write fails.
        RuntimeError: If the fitted model returns a nonfinite prediction.
    """
    result = HabitatConditionMaps(
        reference_similarity=output_directory / "reference_similarity.tif",
        expected_reference=output_directory / "expected_reference.tif",
        observed_minus_expected=output_directory / "observed_minus_expected.tif",
        standardized_deviation=output_directory / "standardized_deviation.tif",
        inference_status=output_directory / "inference_status.tif",
    )
    response_names = calibration.response_names
    predictor_count = len(calibration.predictor_names)
    prediction_band_indices = tuple(
        reader.band_names.index(name) for name in (*calibration.predictor_names, *response_names)
    )
    status_dtype, status_nodata = inference_status_encoding(predictor_count)
    response_models = RasterResponseModels(calibration.response_models)
    writer_threads = str(int(output_compression_threads))
    aoi_geometry = mapping(aoi)
    crop = geometry_window(reader, [aoi_geometry])
    width, height = int(crop.width), int(crop.height)
    total = math.ceil(width / window_size_pixels) * math.ceil(height / window_size_pixels)
    phase = "Predicting raster windows"
    if progress is not None:
        progress(phase, 0, total)
    with ExitStack() as outputs:
        writers = []
        for path, descriptions, is_status in (
            (result.reference_similarity, ("Reference similarity score",), False),
            (result.expected_reference, response_names, False),
            (result.observed_minus_expected, response_names, False),
            (result.standardized_deviation, response_names, False),
            (result.inference_status, ("Prediction status", "Missing predictor count"), True),
            (result.environmental_distance, BAND_NAMES, False),
        ):
            destination = outputs.enter_context(rasterio.open(
                path, "w", driver="GTiff", width=width, height=height,
                count=len(descriptions), dtype=status_dtype if is_status else "float32",
                nodata=status_nodata if is_status else FLOAT_NODATA,
                crs=reader.crs, transform=window_transform(crop, reader.transform),
                compress="deflate", predictor=2 if is_status else 3,
                tiled=True, blockxsize=256, blockysize=256, interleave="band",
                BIGTIFF="IF_SAFER", NUM_THREADS=writer_threads,
            ))
            destination.descriptions = descriptions
            writers.append(destination)
        similarity, expected, departure, standardized, status, applicability = writers
        applicability.update_tags(**raster_tags())
        similarity.update_tags(
            interpretation="How closely observed vegetation matches the model's expectation "
                           "for the pixel's conditions. Scores range from 0 to 1. "
                           "Higher means a closer match (1 - reference departure percentile).",
            reference_pixels="nodata", value_minimum="0", value_maximum="1",
        )
        status.update_tags(
            status_0="outside assessment", status_1="insufficient predictors",
            status_2="predicted", **{f"status_{status_nodata}": "outside AOI"},
        )

        def window_inputs() -> Iterator[tuple[_OutputWindow, _WindowCalculation | None]]:
            """Read only the inputs needed by each output window.

            Yields:
                Output location and optional prediction to execute.
            """
            for row in range(0, height, window_size_pixels):
                for column in range(0, width, window_size_pixels):
                    destination_window = Window(
                        column, row, min(window_size_pixels, width - column),
                        min(window_size_pixels, height - row),
                    )
                    source_window = Window(
                        crop.col_off + column, crop.row_off + row,
                        destination_window.width, destination_window.height,
                    )
                    inside = reader.read_prediction_aoi(source_window)
                    if inside is None:
                        inside = geometry_mask(
                            [aoi_geometry],
                            out_shape=(int(source_window.height), int(source_window.width)),
                            transform=window_transform(source_window, reader.transform), invert=True,
                        )
                    if not inside.any():
                        yield _OutputWindow(destination_window), None
                        continue
                    data = reader.read_window(
                        source_window, band_indices=prediction_band_indices, prediction_aoi=inside,
                    )
                    if data is None:
                        yield _OutputWindow(destination_window, inside), None
                        continue
                    yield _OutputWindow(destination_window), partial(
                        predict_raster_window,
                        data.values[:predictor_count], data.values[predictor_count:],
                        predictor_names=calibration.predictor_names, response_names=response_names,
                        response_models=response_models, reference_rmses=calibration.reference_rmses,
                        reference_distribution=calibration.reference_distribution,
                        environmental_applicability=calibration.environmental_applicability,
                        aoi_pixel_mask=inside, reference_pixel_mask=inside & data.reference_mask,
                        assessment_pixel_mask=data.assessment_mask,
                        maximum_predictor_missing_fraction=calibration.maximum_predictor_missing_fraction,
                    )

        predictions = outputs.enter_context(closing(_predict_windows(window_inputs(), prediction_workers)))
        for completed, (output, prediction) in enumerate(predictions, start=1):
            destination_window = output.destination
            # Empty AOI windows keep the declared NoData values in all rasters.
            if output.outside_assessment is not None:
                codes = np.full(output.outside_assessment.shape, status_nodata, dtype=status_dtype)
                codes[output.outside_assessment] = STATUS_OUTSIDE_TARGET
                status.write(codes, 1, window=destination_window)
            elif prediction is not None:
                scores = prediction.departure_percentile.copy()
                defined = scores != FLOAT_NODATA
                scores[defined] = 1.0 - scores[defined]
                similarity.write(scores, 1, window=destination_window)
                expected.write(prediction.expected_reference, window=destination_window)
                departure.write(prediction.observed_minus_expected, window=destination_window)
                standardized.write(prediction.standardized_deviation, window=destination_window)
                status.write(prediction.inference_status, window=destination_window)
                applicability.write(prediction.environmental_distance, window=destination_window)
            if progress is not None:
                progress(phase, completed, total)
    return result
