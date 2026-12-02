"""Nearest environmental analogues for the joint reference-condition assessment."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.neighbors import KDTree


BAND_NAMES = (
    "Predictor distance within 95th-percentile cutoff?",
    "Predictor distance to nearest reference (in standard deviations)",
)
OUTSIDE, WITHIN, UNKNOWN = 0, 1, 2


@dataclass(frozen=True)
class ReferenceEnvironments:
    """One standardized nearest-neighbor index per observed landform, or one overall."""

    has_landform: bool
    center: np.ndarray
    scale: np.ndarray
    trees: dict[float, KDTree | None]

    @classmethod
    def fit(
        cls, predictors: np.ndarray, weights: np.ndarray, has_landform: bool,
    ) -> ReferenceEnvironments:
        """Fit on complete reference rows. The optional categorical column comes last."""
        continuous = predictors[:, :-1] if has_landform else predictors
        landforms = predictors[:, -1] if has_landform else np.zeros(len(predictors))
        center = np.average(continuous, axis=0, weights=weights)
        varies = np.ptp(continuous, axis=0) > 0
        # Preserve the exact value of constant columns when comparing new environments.
        center[~varies] = continuous[0, ~varies]
        scale = np.zeros_like(center)
        scale[varies] = np.sqrt(np.average(
            (continuous[:, varies] - center[varies]) ** 2, axis=0, weights=weights,
        ))
        scaled = (continuous[:, varies] - center[varies]) / scale[varies]
        trees = {
            group: KDTree(scaled[landforms == group]) if varies.any() else None
            for group in np.unique(landforms)
        }
        return cls(has_landform, center, scale, trees)

    def distances(self, predictors: np.ndarray) -> np.ndarray:
        """Return RMS standardized distance, infinity for novel environments, NaN for missing inputs."""
        continuous = predictors[:, :-1] if self.has_landform else predictors
        landforms = predictors[:, -1] if self.has_landform else np.zeros(len(predictors))
        complete = np.isfinite(predictors).all(axis=1)
        distances = np.full(len(predictors), np.nan)
        distances[complete] = np.inf
        varies = self.scale > 0
        comparable = complete & (continuous[:, ~varies] == self.center[~varies]).all(axis=1)
        for group, tree in self.trees.items():
            rows = comparable & (landforms == group)
            if rows.any():
                if tree is None:
                    distances[rows] = 0.0
                else:
                    scaled = (continuous[rows][:, varies] - self.center[varies]) / self.scale[varies]
                    distances[rows] = tree.query(scaled, k=1)[0][:, 0] / np.sqrt(varies.sum())
        return distances


@dataclass(frozen=True)
class EnvironmentalApplicability:
    """Reference lookup, finite held-out 95th percentile and spatial validation diagnostics."""

    reference: ReferenceEnvironments | None
    cutoff: float | None
    validation: dict


def raster_tags(calibration: EnvironmentalApplicability | None) -> dict[str, str]:
    """Metadata shared by the library and CLI GeoTIFFs."""
    cutoff = None if calibration is None else calibration.cutoff
    return {
        "band_1_description": "Whether the pixel has a reference match within the "
                              "area-weighted 95th percentile of held-out reference distances.",
        "band_2_description": "Distance to the reference pixel with the closest predictor "
                              "values. Each varying predictor is scaled by its reference "
                              "standard deviation. Zero means an exact match.",
        "status_0": "No",
        "status_1": "Yes",
        "status_2": "Unknown",
        "distance_units": "RMS standardized continuous predictor difference",
        "distance_cutoff_95": "unavailable" if cutoff is None else str(cutoff),
        "reference_pixels": "nodata",
    }


def applicability_window(
    calibration: EnvironmentalApplicability | None, predictors: np.ndarray,
    assessment: np.ndarray, nodata: float,
) -> np.ndarray:
    """Classify assessed non-reference pixels independently of vegetation observations."""
    output = np.full((2, *assessment.shape), nodata, dtype=np.float32)
    output[0, assessment] = UNKNOWN
    if calibration is None or calibration.reference is None or not assessment.any():
        return output
    distances = calibration.reference.distances(predictors[:, assessment].T)
    statuses = np.full(len(distances), UNKNOWN, dtype=np.float32)
    statuses[np.isposinf(distances)] = OUTSIDE
    finite = np.isfinite(distances)
    if calibration.cutoff is not None:
        statuses[finite] = np.where(distances[finite] <= calibration.cutoff, WITHIN, OUTSIDE)
    output[0, assessment] = statuses
    output[1, assessment] = np.where(finite, distances, nodata)
    return output
