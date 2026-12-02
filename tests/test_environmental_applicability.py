"""Check environmental distance independently of vegetation responses and raster I/O."""

import unittest

import numpy as np
import pandas as pd

from scripts.environmental_applicability import (
    EnvironmentalApplicability, ReferenceEnvironments, distance_window,
)
from scripts.habitat_training import fit_environmental_applicability


class EnvironmentalApplicabilityTests(unittest.TestCase):
    def test_area_weighted_holdout_distance_uses_other_folds_and_their_scales(self):
        rows = pd.DataFrame({
            "rain": [0, 2, 4, 6], "spatial_fold": [1, 1, 2, 2],
            "area_weight_m2": [1, 30, 30, 1],
        })
        errors = pd.DataFrame({"tree_cover": [-1, -2, 4, 9]})
        fit = fit_environmental_applicability(rows, ("rain",), None, errors)
        self.assertEqual(fit.validation["comparable_holdout_area_m2"], 62)
        quarters = fit.validation["error_by_distance_quarter"]
        self.assertEqual(quarters[0]["mean_absolute_error"]["tree_cover"], 3)
        self.assertEqual(quarters[-1]["mean_absolute_error"]["tree_cover"], 5)
        np.testing.assert_array_equal(fit.reference.distances(rows[["rain"]].to_numpy()), 0)

    def test_window_reports_exact_matches_novelty_and_unknowns(self):
        training = np.array([[0., 10., 5.], [2., 10., 5.], [4., 10., 9.]])
        reference = ReferenceEnvironments.fit(training, np.ones(3), True)
        # Landform 9 only occurs at rain 4.
        unit_distance = reference.distances(np.array([[1., 10., 5.]])).item()
        fit = EnvironmentalApplicability(reference, {})
        pixels = np.array([
            [0, 10, 5], [1, 10, 5], [0, 10, 9], [0, 10, 3],
            [0, 11, 5], [np.nan, 10, 5], [0, 10, np.nan], [0, 10, 5],
        ]).T[:, None, :]
        assessed = np.array([[True] * 7 + [False]])
        distance, = distance_window(fit, pixels, assessed, -9999.)
        np.testing.assert_allclose(distance[0, :3], [0, unit_distance, 4 * unit_distance])
        np.testing.assert_array_equal(distance[0, 3:], -9999)

    def test_missing_holdout_analogues_still_allow_exact_matches(self):
        rows = pd.DataFrame({
            "landform": [1., 2., np.nan], "spatial_fold": [1, 2, 2], "area_weight_m2": 1.,
        })
        errors = pd.DataFrame({"cover": [2, 1, 5]})
        fit = fit_environmental_applicability(rows, ("landform",), "landform", errors)
        self.assertEqual(fit.validation["novel_holdout_pixels"], 2)
        self.assertEqual(fit.validation["unknown_holdout_pixels"], 1)
        pixels = np.array([[[1., 3.]]])
        mask = np.ones((1, 2), dtype=bool)
        distance, = distance_window(fit, pixels, mask, -9999.)
        np.testing.assert_array_equal(distance[0], [0, -9999])
        empty = fit_environmental_applicability(rows.assign(landform=np.nan), ("landform",), "landform", errors)
        for calibration in (None, empty):
            distance, = distance_window(calibration, pixels, mask, -9999.)
            np.testing.assert_array_equal(distance, -9999)
