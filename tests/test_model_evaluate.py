"""Metric and calibration helpers of isl/model/evaluate.py on hand-made inputs."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from isl.model.evaluate import (ASSESSED, auprc, auroc, calibrate, cluster_ci, ece,  # noqa: E402
                                fit_temperature, sigmoid)
from isl.synthesis_v2 import TARGETS  # noqa: E402


class TestMetrics(unittest.TestCase):
    def test_auroc(self):
        self.assertEqual(auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]), 1.0)
        self.assertEqual(auroc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]), 0.0)
        self.assertEqual(auroc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]), 0.5)
        self.assertIsNone(auroc([0.1, 0.2], [1, 1]))

    def test_auprc_and_ece(self):
        self.assertEqual(auprc([0.9, 0.8, 0.1], [1, 1, 0]), 1.0)
        self.assertAlmostEqual(ece([0.05] * 10 + [0.95] * 10, [0] * 10 + [1] * 10), 0.05)

    def test_cluster_ci_counts_clips(self):
        r = cluster_ci([1, 1, 0, 0], [1, 1, 1, 1], ["a", "a", "b", "b"])
        self.assertEqual(r["value"], 0.5)
        self.assertEqual((r["n"], r["n_clips"]), (4, 2))
        self.assertLessEqual(r["ci95"][0], 0.5)
        self.assertIsNone(cluster_ci([], [], [])["value"])

    def test_temperature_recovers_scale(self):
        rng = np.random.default_rng(0)
        z = rng.normal(0, 3, 4000)
        y = (rng.random(4000) < sigmoid(z)).astype(float)
        self.assertAlmostEqual(fit_temperature(z * 2.0, y), 2.0, delta=0.3)

    def test_calibrate_thresholds_respect_val_false_alarms(self):
        rng = np.random.default_rng(1)
        items, logits = [], []
        for k in range(600):
            kind = "positive" if k < 200 else "single"
            y = np.zeros(8, np.float32)
            if kind == "single":
                y[ASSESSED[k % len(ASSESSED)]] = 1
            items.append({"kind": kind, "y": y, "w": np.where([t.endswith("movement") for t in TARGETS], 0, 1)
                          .astype(np.float32), "real": k < 50, "sign": 0, "source": f"c{k % 40}"})
            logits.append(np.where(y > 0, 3.0, -3.0) + rng.normal(0, 1.5, 8))
        pred = {"clip": np.array(logits), "match": np.zeros(600)}
        pres = [{"match": 1.0, "match_w": 1.0, "target_sign": 0} for _ in items]
        cal = calibrate(items, pres, pred)
        for i in ASSESSED:
            c = cal["targets"][TARGETS[i]]
            self.assertTrue(c["calibrated"])
            p = sigmoid(pred["clip"][:200, i] / c["temperature"])
            self.assertLessEqual((p >= c["tau_hi"]).mean(), 0.05)
            self.assertLessEqual(c["tau_lo"], c["tau_hi"])
        self.assertFalse(any(k.endswith("movement") for k in cal["targets"]))

    def test_sign_difference_labels(self):
        from isl.model.evaluate import clip_descriptor, sign_difference_labels
        rng = np.random.default_rng(0)
        descs = []
        for sign, shift in ((0, 0.0), (1, 0.0), (2, 3.0)):
            for _ in range(6):
                X = rng.normal(0, 0.3, (20, 93)).astype(np.float32)
                X[:, 0:29] += shift                                  # dominant handshape differs for sign 2
                M = np.ones((20, 9), bool)
                seg = np.array(["rest"] * 2 + ["move"] * 16 + ["rest"] * 2)
                descs.append((sign, clip_descriptor(X, M, seg)))
        differs, d = sign_difference_labels(descs, 3)
        hs = TARGETS.index("dominant.handshape")
        self.assertTrue(differs[0, 2, hs] and differs[2, 1, hs])
        self.assertFalse(differs[0, 1, hs])
        self.assertTrue(np.isnan(d[0, 0, hs]))
        self.assertTrue(np.isnan(d[0, 2, TARGETS.index("dominant.movement")]))

    def test_platt_can_shift(self):
        from isl.model.evaluate import fit_platt
        rng = np.random.default_rng(0)
        z = rng.normal(0, 2, 5000)
        y = (rng.random(5000) < sigmoid(1.5 * z - 2.0)).astype(float)
        a, b = fit_platt(z + 0.0, y)       # robust version: smoothed targets barely matter at n = 5000
        self.assertAlmostEqual(a, 1.5, delta=0.15)
        self.assertAlmostEqual(b, -2.0, delta=0.2)
        p = sigmoid(a * z + b)
        self.assertLess(ece(p, y), 0.03)

    def test_platt_calibration_record(self):
        items = [{"kind": "positive" if k < 100 else "single", "y": np.eye(8, dtype=np.float32)[0] * (k >= 100),
                  "w": np.ones(8, np.float32), "real": k < 30, "sign": 0, "source": f"c{k % 20}"} for k in range(300)]
        rng = np.random.default_rng(2)
        logits = np.array([np.where(it["y"] > 0, 4.0, 2.0) + rng.normal(0, 1, 8) for it in items])
        pres = [{"match": 1.0, "match_w": 1.0, "target_sign": 0} for _ in items]
        cal = calibrate(items, pres, {"clip": logits, "match": rng.normal(0, 1, 300)}, method="platt")
        c = cal["targets"][TARGETS[0]]
        self.assertEqual(c["method"], "platt")
        self.assertLess(c["b"], 0)                       # shifted: negatives had positive logits

    def test_no_threshold_when_correct_items_saturate(self):
        items = [{"kind": "positive" if k < 100 else "single", "y": np.eye(8, dtype=np.float32)[0] * (k >= 100),
                  "w": np.ones(8, np.float32), "real": k < 30, "sign": 0, "source": f"c{k % 20}"} for k in range(300)]
        logits = np.zeros((300, 8))
        logits[:20, 0] = 1e4                       # 20% of correct items saturate at p = 1.0
        logits[100:, 0] = 1e4
        pres = [{"match": 1.0, "match_w": 1.0, "target_sign": 0} for _ in items]
        cal = calibrate(items, pres, {"clip": logits, "match": np.zeros(300)})
        c = cal["targets"][TARGETS[0]]
        self.assertEqual(c["rule"], "no_threshold")
        self.assertTrue(np.isinf(c["tau_hi_score"]))

    def test_threshold_found_when_probabilities_saturate_but_scores_differ(self):
        """Regression: thresholds are searched on scores, so p rounding to 1.0 cannot create ties."""
        items = [{"kind": "positive" if k < 100 else "single", "y": np.eye(8, dtype=np.float32)[0] * (k >= 100),
                  "w": np.ones(8, np.float32), "real": k < 30, "sign": 0, "source": f"c{k % 20}"} for k in range(300)]
        logits = np.zeros((300, 8))
        logits[:100, 0] = np.linspace(50, 60, 100)      # correct items: p == 1.0 after the sigmoid ...
        logits[100:, 0] = np.linspace(70, 90, 200)      # ... errors score higher still
        pres = [{"match": 1.0, "match_w": 1.0, "target_sign": 0} for _ in items]
        cal = calibrate(items, pres, {"clip": logits, "match": np.zeros(300)}, method="platt")
        c = cal["targets"][TARGETS[0]]
        self.assertEqual(c["rule"], "fa+precision")
        self.assertTrue(np.isfinite(c["tau_hi_score"]))

    def test_platt_separable_data_stays_finite_and_positive(self):
        """Regression: the plain-Newton Platt diverged (slopes ~1e6, some negative) on separable data."""
        from isl.model.evaluate import fit_platt
        z = np.r_[np.linspace(-30, -10, 200), np.linspace(10, 40, 50)]
        y = np.r_[np.zeros(200), np.ones(50)]
        a, b = fit_platt(z, y)
        self.assertTrue(0 < a < 10)
        self.assertTrue(np.isfinite(b))
        p = sigmoid(a * z + b)
        self.assertTrue((np.diff(p[np.argsort(z)]) >= 0).all())          # ranking preserved

    def test_platt_never_reverses_ranking(self):
        from isl.model.evaluate import fit_platt
        z = np.linspace(-5, 5, 300)
        y = (z < 0).astype(float)                    # scores anti-correlated with labels
        self.assertIsNone(fit_platt(z, y))           # caller falls back to temperature

    def test_calibrate_falls_back_when_platt_not_monotone(self):
        items = [{"kind": "positive" if k < 100 else "single", "y": np.eye(8, dtype=np.float32)[0] * (k >= 100),
                  "w": np.ones(8, np.float32), "real": k < 30, "sign": 0, "source": f"c{k % 20}"} for k in range(300)]
        logits = np.zeros((300, 8))
        logits[:100, 0] = 5.0                          # correct items score HIGHER than errors
        logits[100:, 0] = -5.0
        pres = [{"match": 1.0, "match_w": 1.0, "target_sign": 0} for _ in items]
        cal = calibrate(items, pres, {"clip": logits, "match": np.zeros(300)}, method="platt")
        c = cal["targets"][TARGETS[0]]
        self.assertEqual(c["method"], "temperature")
        self.assertTrue(c["platt_fallback"])


if __name__ == "__main__":
    unittest.main()
