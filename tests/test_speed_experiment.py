"""Experiment 0 harness: the role guard refuses test-session clips; statistics helpers."""

import importlib.util
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


def harness():
    spec = importlib.util.spec_from_file_location("speed_experiment", ROOT / "scripts" / "speed_experiment.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@unittest.skipUnless(HAVE_TORCH, "torch missing")
class TestHarness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = harness()
        cls.cfg = json.loads((ROOT / "configs" / "speed_experiment.json").read_text())
        cls.fold = json.loads((ROOT / "configs" / "folds_loso6.json").read_text())["folds"][cls.cfg["fold"]]

    def test_guard_refuses_test_and_unknown_clips(self):
        g = self.h.RoleGuard(self.fold["role"], self.cfg["allowed_roles"])
        test_clips = [p for p, r in self.fold["role"].items() if r == "test"]
        self.assertEqual(len(test_clips), 27)
        for p in test_clips:
            with self.assertRaises(PermissionError):
                g.open_clip(p)
        with self.assertRaises(PermissionError):
            g.open_clip("preprocessed/Greetings/48. Hello/NOT_A_CLIP.mp4")
        self.assertEqual(g.opened, [])
        self.assertNotIn("test", self.cfg["allowed_roles"])
        val = next(p for p, r in self.fold["role"].items() if r == "val")
        from isl.landmarks_io import landmark_path
        if not landmark_path(val).exists():
            self.skipTest("dataset landmarks missing (fresh clone): refusal checks above still ran")
        g.open_clip(val)
        self.assertEqual(g.opened, [val])

    def test_evaluation_set_is_the_validation_session(self):
        import csv
        sess = {r["file_path"]: r["session_id"] for r in csv.DictReader(open(ROOT / "reports" / "recording_sessions.csv"))}
        val = [p for p, r in self.fold["role"].items() if r == self.cfg["evaluate_role"]]
        self.assertEqual(len(val), 36)
        self.assertEqual({sess[p] for p in val}, set(self.fold["val_sessions"]))
        self.assertEqual(self.fold["val_sessions"], ["S1"])

    def test_bootstrap_helpers(self):
        b = self.h.boot([1.0, 0.0, 1.0, np.nan], 500, 0)
        self.assertAlmostEqual(b["value"], 2 / 3)
        self.assertEqual(b["n_clips"], 3)
        d = self.h.boot([1.0, 1.0, 1.0], 500, 0, paired_base=[0.0, 1.0, 1.0])
        self.assertAlmostEqual(d["value"], 1 / 3)
        a = self.h.boot_auroc([5.0, 6.0, 7.0], [[0.0] * 8, [1.0] * 8, [2.0] * 8], 200, 0)
        self.assertEqual(a["value"], 1.0)

    def test_realistic_set_names_exist(self):
        from isl import speed_variants as sv
        labels = np.array(["rest"] * 5 + ["hold"] * 5 + ["move"] * 10 + ["hold"] * 5 + ["rest"] * 5)
        names = set(sv.variant_maps(30, labels, self.cfg["variants"]))
        self.assertTrue(set(self.cfg["realistic_set"]) <= names)
        self.assertTrue(set(self.cfg["slow_set"]) <= names)


if __name__ == "__main__":
    unittest.main()
