"""Check environmental support independently of vegetation responses and raster I/O."""

import unittest

import numpy as np
import pandas as pd

from scripts.environmental_applicability import (
    EnvironmentalApplicability, ReferenceEnvironments, applicability_window,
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
        # Each training fold has a two-unit range and weights 1 and 30.
        fold_sd = 2 * np.sqrt(30) / 31
        self.assertAlmostEqual(fit.cutoff, 2 / fold_sd)
        self.assertEqual(fit.validation["comparable_holdout_area_m2"], 62)
        quarters = fit.validation["error_by_distance_quarter"]
        self.assertEqual(quarters[0]["mean_absolute_error"]["tree_cover"], 3)
        self.assertEqual(quarters[-1]["mean_absolute_error"]["tree_cover"], 5)
        np.testing.assert_array_equal(fit.reference.distances(rows[["rain"]].to_numpy()), 0)

    def test_window_reports_exact_matches_novelty_and_unknowns(self):
        training = np.array([[0., 10., 5.], [2., 10., 5.], [4., 10., 9.]])
        reference = ReferenceEnvironments.fit(training, np.ones(3), True)
        # A value at the cutoff is supported. Landform 9 only occurs at rain 4.
        cutoff = reference.distances(np.array([[1., 10., 5.]])).item()
        fit = EnvironmentalApplicability(reference, cutoff, {})
        pixels = np.array([
            [0, 10, 5], [1, 10, 5], [0, 10, 9], [0, 10, 3],
            [0, 11, 5], [np.nan, 10, 5], [0, 10, np.nan], [0, 10, 5],
        ]).T[:, None, :]
        assessed = np.array([[True] * 7 + [False]])
        status, distance = applicability_window(fit, pixels, assessed, -9999.)
        np.testing.assert_array_equal(status[0], [1, 1, 0, 0, 0, 2, 2, -9999])
        np.testing.assert_allclose(distance[0, :3], [0, cutoff, 4 * cutoff])
        np.testing.assert_array_equal(distance[0, 3:], -9999)

    def test_unavailable_holdout_threshold_keeps_novel_and_unknown_distinct(self):
        rows = pd.DataFrame({
            "landform": [1., 2., np.nan], "spatial_fold": [1, 2, 2], "area_weight_m2": 1.,
        })
        errors = pd.DataFrame({"cover": [2, 1, 5]})
        fit = fit_environmental_applicability(rows, ("landform",), "landform", errors)
        self.assertIsNone(fit.cutoff)
        self.assertEqual(fit.validation["novel_holdout_pixels"], 2)
        self.assertEqual(fit.validation["unknown_holdout_pixels"], 1)
        pixels = np.array([[[1., 3.]]])
        mask = np.ones((1, 2), dtype=bool)
        status, distance = applicability_window(fit, pixels, mask, -9999.)
        np.testing.assert_array_equal(status[0], [2, 0])
        np.testing.assert_array_equal(distance[0], [0, -9999])
        empty = fit_environmental_applicability(rows.assign(landform=np.nan), ("landform",), "landform", errors)
        for calibration in (None, empty):
            status, distance = applicability_window(calibration, pixels, mask, -9999.)
            np.testing.assert_array_equal(status, 2)
            np.testing.assert_array_equal(distance, -9999)
