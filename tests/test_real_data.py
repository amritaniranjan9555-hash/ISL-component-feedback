"""Integration tests on the real extracted data (skipped if files are absent)."""

import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from isl.compare import COMPONENTS, compare_hand  # noqa: E402
from isl.landmarks_io import load_landmarks, load_npz  # noqa: E402
from isl.pipeline import process, seg_from_arrays, to_arrays  # noqa: E402

LM = ROOT / "landmarks/Greetings/55. Thank you/MVI_9986.npz"
LM2 = ROOT / "landmarks/Greetings/55. Thank you/MVI_9985.npz"
FEAT = ROOT / "features/Greetings/55. Thank you/MVI_9986.npz"
SCALER = ROOT / "features/handshape_scaler.json"


@unittest.skipUnless(LM.exists() and LM2.exists() and SCALER.exists(), "real data not available")
class TestRealData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import json
        cls.std = np.array(json.loads(SCALER.read_text())["std"])
        raw = load_landmarks(LM)
        clean, feats, segs = process(raw)
        cls.A = to_arrays(raw, clean, feats, segs)
        raw2 = load_landmarks(LM2)
        cls.B = to_arrays(raw2, *process(raw2))

    def test_raw_file_unchanged_by_processing(self):
        before = LM.stat().st_mtime
        process(load_landmarks(LM))
        self.assertEqual(before, LM.stat().st_mtime)

    def test_saved_features_match_recomputation(self):
        if not FEAT.exists():
            self.skipTest("features not extracted")
        F = load_npz(FEAT)
        for k in ("handshape_right", "movement_right", "orientation_left"):
            self.assertTrue(np.array_equal(F[k], self.A[k], equal_nan=True), k)
        self.assertTrue(np.array_equal(F["segment_labels_right"], self.A["segment_labels_right"]))

    def test_self_comparison_is_zero(self):
        for hand in ("left", "right"):
            seg = seg_from_arrays(self.A, hand)
            res = compare_hand(self.A, seg, self.A, seg, hand, self.std)
            for c in COMPONENTS:
                self.assertEqual(res[c].status, "ok", (hand, c))
                # orientation uses arccos of unit-vector dot products, whose
                # rounding gives ~1e-7 degrees instead of exactly 0
                self.assertLess(res[c].distance, 1e-5, (hand, c))

    def test_real_pair_finite_and_positive(self):
        for hand in ("left", "right"):
            res = compare_hand(self.A, seg_from_arrays(self.A, hand), self.B,
                               seg_from_arrays(self.B, hand), hand, self.std)
            for c in COMPONENTS:
                self.assertEqual(res[c].status, "ok")
                self.assertTrue(np.isfinite(res[c].distance) and res[c].distance > 0)
                p = res[c].path
                self.assertTrue((np.diff(p, axis=0) >= 0).all())

    def test_perturbed_location_increases_distance(self):
        hand = "right"
        B2 = dict(self.B)
        B2["location_right"] = self.B["location_right"] + np.array([0.3, 0.0, 0, 0, 0, 0, 0])
        sa, sb = seg_from_arrays(self.A, hand), seg_from_arrays(self.B, hand)
        d0 = compare_hand(self.A, sa, self.B, sb, hand, self.std)["location"].distance
        d1 = compare_hand(self.A, sa, B2, sb, hand, self.std)["location"].distance
        self.assertGreater(d1, d0)


if __name__ == "__main__":
    unittest.main()
