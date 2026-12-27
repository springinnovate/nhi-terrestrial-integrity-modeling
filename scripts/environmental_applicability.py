"""Nearest environmental analogues for the joint reference-condition assessment."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.neighbors import KDTree


BAND_NAMES = (
    "Predictor distance to nearest reference (in standard deviations)",
)


def _nearest_distances(tree: KDTree, points: np.ndarray) -> np.ndarray:
    """Return distances to the nearest reference in fitted predictor order.

    Args:
        tree: Standardized and weighted reference coordinates for one landform.
        points: Standardized and weighted query rows for the same landform.

    Returns:
        Euclidean distances using the original sequential float64 sum.
        Narrow stacks, small queries and large reference groups use the
        original tree directly.
    """
    # On narrow stacks the tree prunes efficiently. Bound the dense search
    # to moderate groups and 128 queries per block (under 6 MiB of scores).
    references = np.asarray(tree.data)
    count, dimensions = references.shape
    if dimensions < 12 or len(points) < 256 or not 64 <= count <= 6000:
        return tree.query(points, k=1)[0][:, 0]

    points = np.ascontiguousarray(points, dtype=np.float64)
    maximum = np.maximum(np.abs(references).max(), np.abs(points).max())
    precision = np.finfo(np.float64)
    if not np.isfinite(maximum) or maximum > np.sqrt(precision.max / (8 * dimensions)):
        return tree.query(points, k=1)[0][:, 0]

    # With coordinates bounded by M, each length-d inner product sums
    # terms bounded by M^2. Squared differences are bounded by 4*M^2.
    # Budget 64*d^2 rounding errors for the two scores and the two original
    # sums, including subnormal products. Absolute error matters when
    # nearby points have large norms and the scores almost cancel.
    tolerance = 64 * dimensions**2 * (precision.eps * maximum**2 + precision.tiny)
    half_norms = np.einsum("ij,ij->i", references, references) * 0.5
    result = np.empty(len(points))
    for start in range(0, len(points), 128):
        block = points[start:start + 128]
        # Maximize x.y - |y|^2/2. The omitted |x|^2 is common to every
        # reference. Never use these scores as numerical distances.
        scores = block @ references.T
        scores -= half_norms
        indices = scores.argmax(axis=1)
        chosen = np.arange(len(block)), indices
        best = scores[chosen]
        scores[chosen] = -np.inf
        ambiguous = best - scores.max(axis=1) <= tolerance
        del scores

        # Match the tree's left-to-right reduction, including its square root.
        delta = references[indices] - block
        squared = np.zeros(len(block))
        for column in delta.T:
            squared += column * column
        distances = np.sqrt(squared)
        if ambiguous.any():
            distances[ambiguous] = tree.query(block[ambiguous], k=1)[0][:, 0]
        result[start:start + len(block)] = distances
    return result


@dataclass(frozen=True)
class ReferenceEnvironments:
    """One standardized nearest-neighbor index per observed landform, or one overall."""

    has_landform: bool
    center: np.ndarray
    scale: np.ndarray
    variable_weights: np.ndarray
    trees: dict[float, KDTree | None]

    @classmethod
    def fit(
        cls, predictors: np.ndarray, weights: np.ndarray, has_landform: bool,
        predictor_weights: np.ndarray | None = None,
    ) -> ReferenceEnvironments:
        """Index standardized continuous coordinates multiplied by their distance weights.

        Args:
            predictors: Complete reference rows, with the optional category last.
            weights: Reference area represented by each row.
            has_landform: Whether the last column defines exact-match groups.
            predictor_weights: Positive multipliers in continuous column order, default one.

        Returns:
            The lookup used to measure distance from new pixels to these references.
        """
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
        variable_weights = np.ones(varies.sum()) if predictor_weights is None else predictor_weights[varies]
        scaled = (continuous[:, varies] - center[varies]) / scale[varies] * variable_weights
        trees = {
            group: KDTree(scaled[landforms == group]) if varies.any() else None
            for group in np.unique(landforms)
        }
        return cls(has_landform, center, scale, variable_weights, trees)

    def distances(self, predictors: np.ndarray) -> np.ndarray:
        """Measure distance to the closest reference in each row's landform.

        Args:
            predictors: Query rows in the predictor order used to fit the index.

        Returns:
            RMS standardized distances, infinity for novel environments and
            NaN for incomplete rows.
        """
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
                    nearest = _nearest_distances(tree, scaled * self.variable_weights)
                    distances[rows] = nearest / np.sqrt(varies.sum())
        return distances


@dataclass(frozen=True)
class EnvironmentalApplicability:
    """Reference lookup, and spatial validation diagnostics."""

    reference: ReferenceEnvironments | None
    validation: dict


def raster_tags() -> dict[str, str]:
    """Metadata shared by the library and CLI predictor distance GeoTIFFs."""
    return {
        "band_1_description": "Distance to the reference pixel with the closest predictor "
                              "values. Each varying predictor is scaled by its reference "
                              "standard deviation and multiplied by its distance weight. Zero means an exact match.",
        "distance_units": "RMS standardized continuous predictor difference",
        "reference_pixels": "nodata",
    }


def distance_window(
    calibration: EnvironmentalApplicability | None, predictors: np.ndarray,
    assessment: np.ndarray, nodata: float,
) -> np.ndarray:
    """Map the continuous distance wherever a comparable reference exists."""
    output = np.full((1, *assessment.shape), nodata, dtype=np.float32)
    if calibration is None or calibration.reference is None or not assessment.any():
        return output
    distances = calibration.reference.distances(predictors[:, assessment].T)
    output[0, assessment] = np.where(np.isfinite(distances), distances, nodata)
    return output
