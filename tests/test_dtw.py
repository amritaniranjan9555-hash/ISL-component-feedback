import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from isl.dtw import (angular_deg, band_limits, cost_along_path, dtw_cost_matrix,  # noqa: E402
                     dtw_sequences, euclidean, make_standardized_rms)


def curve(n, phase=0.0):
    t = np.linspace(0, 1, n)
    return np.column_stack([np.sin(2 * np.pi * t + phase), np.cos(np.pi * t)])


def brute_force_dtw(cost):
    n, m = cost.shape
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = cost[i - 1, j - 1] + min(D[i - 1, j - 1], D[i - 1, j], D[i, j - 1])
    return D[n, m]


class TestDTW(unittest.TestCase):
    def test_identical_sequence_zero_distance(self):
        a = curve(30)
        r = dtw_sequences(a, a, np.ones(30, bool), np.ones(30, bool), euclidean)
        self.assertEqual(r.status, "ok")
        self.assertAlmostEqual(r.distance, 0.0, places=12)
        np.testing.assert_array_equal(r.path, np.column_stack([np.arange(30)] * 2))

    def test_matches_brute_force_without_band(self):
        rng = np.random.default_rng(1)
        cost = rng.random((17, 23))
        total, _ = dtw_cost_matrix(cost, window=None)
        self.assertAlmostEqual(total, brute_force_dtw(cost), places=10)

    def test_different_lengths_align(self):
        a, b = curve(25), curve(45)            # same shape, different speed
        r = dtw_sequences(a, b, np.ones(25, bool), np.ones(45, bool), euclidean, window=0.25)
        self.assertEqual(r.status, "ok")
        self.assertLess(r.distance, 0.05)
        c = curve(45, phase=1.5)                # different shape
        r2 = dtw_sequences(a, c, np.ones(25, bool), np.ones(45, bool), euclidean, window=0.25)
        self.assertGreater(r2.distance, 5 * r.distance)

    def test_perturbation_increases_distance(self):
        a = curve(30)
        b = curve(36)
        rng = np.random.default_rng(2)
        clean = dtw_sequences(a, b, np.ones(30, bool), np.ones(36, bool), euclidean).distance
        noisy = dtw_sequences(a, b + rng.normal(0, 0.3, b.shape), np.ones(30, bool),
                              np.ones(36, bool), euclidean).distance
        shifted = dtw_sequences(a, b + [0.5, 0.0], np.ones(30, bool), np.ones(36, bool),
                                euclidean).distance
        self.assertGreater(noisy, clean)
        self.assertGreater(shifted, clean)

    def test_path_valid_and_monotonic(self):
        rng = np.random.default_rng(3)
        a, b = rng.random((20, 3)), rng.random((31, 3))
        for window in (None, 0.1, 0.3):
            r = dtw_sequences(a, b, np.ones(20, bool), np.ones(31, bool), euclidean, window=window)
            p = r.path
            self.assertEqual(tuple(p[0]), (0, 0))
            self.assertEqual(tuple(p[-1]), (19, 30))
            steps = np.diff(p, axis=0)
            self.assertTrue(((steps >= 0) & (steps <= 1)).all())
            self.assertTrue((steps.sum(axis=1) >= 1).all())
            if window is not None:
                lo, hi = band_limits(20, 31, window)
                self.assertTrue(((p[:, 1] >= lo[p[:, 0]]) & (p[:, 1] <= hi[p[:, 0]])).all())

    def test_band_restricts_warping(self):
        a = np.r_[np.zeros(5), np.ones(25)][:, None]
        b = np.r_[np.zeros(25), np.ones(5)][:, None]
        free = dtw_sequences(a, b, np.ones(30, bool), np.ones(30, bool), euclidean, window=None)
        tight = dtw_sequences(a, b, np.ones(30, bool), np.ones(30, bool), euclidean, window=0.1)
        self.assertLess(free.distance, tight.distance)

    def test_missing_frames_no_nan_no_false_zero(self):
        a = curve(30)
        b = curve(30, phase=1.0)
        b_missing = b.copy()
        valid_b = np.ones(30, bool)
        valid_b[10:18] = False
        b_missing[10:18] = np.nan
        r = dtw_sequences(a, b_missing, np.ones(30, bool), valid_b, euclidean)
        self.assertEqual(r.status, "ok")
        self.assertTrue(np.isfinite(r.distance))
        self.assertGreater(r.distance, 0.05)
        self.assertFalse(np.isin(r.path[:, 1], np.arange(10, 18)).any())
        # zero-filled "missing" data must not be used either
        b_zero = np.where(np.isnan(b_missing), 0.0, b_missing)
        r0 = dtw_sequences(a, b_zero, np.ones(30, bool), valid_b, euclidean)
        self.assertAlmostEqual(r0.distance, r.distance, places=12)

    def test_too_few_frames_is_unavailable_not_zero(self):
        a = curve(30)
        valid = np.zeros(30, bool)
        valid[:3] = True
        r = dtw_sequences(a, a, valid, np.ones(30, bool), euclidean)
        self.assertEqual(r.status, "insufficient_query_frames")
        self.assertIsNone(r.distance)

    def test_nan_cost_rejected(self):
        with self.assertRaises(ValueError):
            dtw_cost_matrix(np.array([[0.0, np.nan], [1.0, 0.0]]))

    def test_reproducible_and_symmetric(self):
        rng = np.random.default_rng(4)
        a, b = rng.random((22, 4)), rng.random((27, 4))
        v1, v2 = np.ones(22, bool), np.ones(27, bool)
        d1 = dtw_sequences(a, b, v1, v2, euclidean).distance
        d2 = dtw_sequences(a, b, v1, v2, euclidean).distance
        d3 = dtw_sequences(b, a, v2, v1, euclidean).distance
        self.assertEqual(d1, d2)
        self.assertAlmostEqual(d1, d3, places=10)

    def test_band_is_symmetric(self):
        for n, m in ((20, 31), (12, 40), (25, 25)):
            lo, hi = band_limits(n, m, 0.25)
            allowed = np.zeros((n, m), bool)
            for i in range(n):
                allowed[i, lo[i]:hi[i] + 1] = True
            lo2, hi2 = band_limits(m, n, 0.25)
            allowed2 = np.zeros((m, n), bool)
            for i in range(m):
                allowed2[i, lo2[i]:hi2[i] + 1] = True
            np.testing.assert_array_equal(allowed, allowed2.T)

    def test_symmetric_distance_with_band(self):
        rng = np.random.default_rng(5)
        a, b = rng.random((18, 3)), rng.random((33, 3))
        d1 = dtw_sequences(a, b, np.ones(18, bool), np.ones(33, bool), euclidean, window=0.2)
        d2 = dtw_sequences(b, a, np.ones(33, bool), np.ones(18, bool), euclidean, window=0.2)
        self.assertAlmostEqual(d1.total_cost, d2.total_cost, places=10)

    def test_metrics(self):
        std = make_standardized_rms([2.0, 4.0])
        self.assertAlmostEqual(std(np.array([[2.0, 0.0]]), np.array([[0.0, 0.0]]))[0, 0],
                               np.sqrt(0.5))
        n = np.array([[1.0, 0, 0, 0, 1.0, 0]])
        m = np.array([[0, 1.0, 0, 0, 1.0, 0]])
        self.assertAlmostEqual(angular_deg(n, m)[0, 0], 45.0)

    def test_cost_along_path_skips_invalid(self):
        a, b = curve(10), curve(10)
        path = np.column_stack([np.arange(10)] * 2)
        valid = np.ones(10, bool)
        valid[:5] = False
        d, frac = cost_along_path(path, a, b, valid, np.ones(10, bool), euclidean)
        self.assertAlmostEqual(d, 0.0)
        self.assertAlmostEqual(frac, 0.5)


if __name__ == "__main__":
    unittest.main()
