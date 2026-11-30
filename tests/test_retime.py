"""DTW re-timing of TCN inputs (tcn_v4, isl/model/retime.py)."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from isl.features_v2 import N_FEATURES, N_MASKS  # noqa: E402
from isl.model import data, retime  # noqa: E402


def seq(n, phase=0.0, seed=0):
    """A smooth multi-feature sequence; all groups present."""
    t = np.linspace(0, 1, n)[:, None]
    k = np.arange(N_FEATURES)[None, :]
    X = np.sin(2 * np.pi * (t + phase) + 0.1 * k).astype(np.float32)
    return X, np.ones((n, N_MASKS), bool)


def item(n, sign=0, real=True, phase=0.0):
    X, M = seq(n, phase)
    fy = np.zeros((n, 8), np.float32)
    fy[n // 2] = 1
    return {"X": X, "M": M, "frame_y": fy, "sign": sign, "real": real, "source": f"s{sign}_{n}",
            "kind": "positive", "tag": "none", "y": np.zeros(8, np.float32), "w": np.ones(8, np.float32),
            "severity": np.zeros(8, np.int64), "severity_w": np.zeros(8, np.float32),
            "error_type": np.full(8, -1, np.int64), "status": ["negative"] * 8}


class TestRetime(unittest.TestCase):
    def test_speed_is_removed(self):
        tpl = {"X": seq(30)[0], "M": seq(30)[1]}
        slow = retime.retime_item(item(45), tpl)
        fast = retime.retime_item(item(20), tpl)
        self.assertEqual(len(slow["X"]), 30)
        self.assertEqual(len(fast["X"]), 30)
        self.assertEqual(slow["retime"], "dtw")
        self.assertLess(np.abs(slow["X"] - tpl["X"]).mean(), 0.06)
        self.assertLess(np.abs(fast["X"] - tpl["X"]).mean(), 0.1)
        self.assertEqual(slow["frame_y"].shape, (30, 8))
        self.assertEqual(slow["frame_y"].max(), 1.0)          # the labelled frame survives

    def test_masked_groups_stay_masked_and_zero(self):
        tpl = {"X": seq(30)[0], "M": seq(30)[1]}
        it = item(40)
        it["M"][:, 8] = False                                  # hand_distance missing everywhere
        it["X"][:, -1] = 0
        r = retime.retime_item(it, tpl)
        self.assertFalse(r["M"][:, 8].any())
        self.assertTrue((r["X"][:, -1] == 0).all())

    def test_linear_fallback(self):
        tpl = {"X": seq(30)[0], "M": seq(30)[1]}
        it = item(40)
        it["M"][:, :] = False
        r = retime.retime_item(it, tpl)
        self.assertEqual(r["retime"], "linear")
        self.assertEqual(len(r["X"]), 30)

    def test_presentation_uses_target_template(self):
        fd = {"signs": ["a", "b"], "train": [item(30, 0), item(34, 0), item(50, 1), item(55, 1)],
              "val": [item(40, 0)], "test": []}
        retime.retime_fold(fd)
        T0, T1 = len(fd["templates"][0]["X"]), len(fd["templates"][1]["X"])
        self.assertNotEqual(T0, T1)
        v = fd["val"][0]
        self.assertEqual(len(data.present(v, 0, 2)["X"]), T0)
        p = data.present(v, 1, 2)
        self.assertEqual(len(p["X"]), T1)                      # no length shortcut for sign match
        self.assertEqual(p["match"], 0.0)
        self.assertTrue((p["w"] == 0).all())
        self.assertEqual(len(data.present(v, 1, 2)["X"]), T1)  # cached path


if __name__ == "__main__":
    unittest.main()
