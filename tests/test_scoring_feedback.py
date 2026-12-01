import json
import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from isl.feedback import ORDER, build_feedback, component_feedback  # noqa: E402
from isl.scoring import band_for, descriptor_check, score_component, tukey_fences  # noqa: E402

NULL = [0.05, 0.06, 0.07, 0.08, 0.08, 0.09, 0.10, 0.11, 0.12, 0.20]


class TestScoring(unittest.TestCase):
    def test_fences_and_bands(self):
        lo, hi = tukey_fences(NULL)
        q1, q3 = np.percentile(NULL, [25, 75])
        self.assertAlmostEqual(hi, q3 + 1.5 * (q3 - q1))
        self.assertEqual(band_for(np.median(NULL), NULL), "close")
        self.assertEqual(band_for((np.median(NULL) + hi) / 2, NULL), "within")
        self.assertEqual(band_for(hi + 1e-6, NULL), "outside")

    def test_unavailable_never_zero(self):
        s = score_component([None] * 15 + [0.1] * 4, NULL)
        self.assertEqual(s["status"], "unavailable")
        self.assertIsNone(s["distance"])
        self.assertIsNone(s["band"])
        self.assertIsNone(s["reference_percentile"])

    def test_assessed_and_percentile(self):
        s = score_component([0.09] * 10 + [None] * 2, NULL)
        self.assertEqual(s["status"], "assessed")
        self.assertAlmostEqual(s["distance"], 0.09)
        self.assertAlmostEqual(s["reference_percentile"], 60.0)

    def test_unreliable_keeps_distance(self):
        s = score_component([0.3] * 10, NULL, quality_ok=False, quality_reason="low coverage")
        self.assertEqual(s["status"], "unreliable")
        self.assertEqual(s["band"], "outside")
        self.assertIn("low coverage", s["reason"])

    def test_descriptor_check(self):
        self.assertEqual(descriptor_check(0.09, NULL)[0], None)
        self.assertEqual(descriptor_check(1.0, NULL)[0], "high")
        self.assertEqual(descriptor_check(-1.0, NULL)[0], "low")
        self.assertEqual(descriptor_check(None, NULL), (None, 0.0))
        self.assertEqual(descriptor_check(1.0, NULL[:3]), (None, 0.0))   # too few refs


def _score(status="assessed", band="close"):
    return {"status": status, "band": band, "reason": "test reason"}


class TestFeedbackRules(unittest.TestCase):
    checks = {
        "hold_dist_chin_est": {"group": "location", "direction": "high", "severity": 2.0},
        "hold_y": {"group": "location", "direction": "low", "severity": 0.5},
        "flex_index": {"group": "handshape", "direction": "high", "severity": 1.0},
    }

    def test_close_has_no_hints(self):
        f = component_feedback("location", _score(band="close"), self.checks, "chin_est", "right")
        self.assertEqual(f["message"], "Your hand location is close to the references.")
        self.assertEqual(f["hints"], [])

    def test_hints_ordered_and_component_specific(self):
        f = component_feedback("location", _score(band="outside"), self.checks, "chin_est", "right")
        self.assertEqual(f["hints"][0], "Try bringing your hand closer to your chin.")
        self.assertIn("raising", f["hints"][1])
        self.assertFalse(any("index" in h for h in f["hints"]))

    def test_unavailable_and_unreliable_get_no_feedback(self):
        for st in ("unavailable", "unreliable"):
            f = component_feedback("handshape", _score(status=st, band="outside"), self.checks,
                                   "chin_est", "right")
            self.assertIsNone(f["message"])
            self.assertEqual(f["hints"], [])
            self.assertIn("not assessed", f["not_assessed"])

    def test_outside_without_descriptor_gets_generic_hint(self):
        f = component_feedback("movement", _score(band="outside"), self.checks, "chin_est", "right")
        self.assertEqual(f["message"], "Your movement differs from the references.")
        self.assertEqual(len(f["hints"]), 1)

    def test_orientation_wording_is_hedged(self):
        chk = {"normal_angle_deg": {"group": "orientation", "direction": "high", "severity": 1.0,
                                    "reference_mean_vector": [0, 0, -1], "learner_vector": [0, 1, 0]}}
        f = component_feedback("orientation", _score(band="outside"), chk, None, "right")
        self.assertEqual(f["message"], "Your palm orientation may need adjustment.")
        self.assertIn("faces towards you", f["hints"][0])
        self.assertIn("upwards", f["hints"][0])


BANK = ROOT / "reference_bank" / "55_thank_you"
LM = ROOT / "landmarks" / "Greetings"


@unittest.skipUnless((BANK / "dtw" / "variability.json").exists(), "reference bank not built")
class TestAssessRealData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from isl.assess import assess
        from isl.landmarks_io import load_landmarks
        cls.assess, cls.load = staticmethod(assess), staticmethod(load_landmarks)
        cls.ty = assess(load_landmarks(LM / "55. Thank you/MVI_9986.npz"), BANK)[0]
        cls.other = assess(load_landmarks(LM / "48. Hello/MVI_0029.npz"), BANK)[0]
        cls.ori_na = assess(load_landmarks(LM / "50. Alright/MVI_9965.npz"), BANK)[0]

    def _consistent(self, result):
        fb = build_feedback(result)
        for hand, h in result["hands"].items():
            self.assertEqual(set(h["components"]), set(ORDER))
            for item in fb["hands"][hand]["components"]:
                s = h["components"][item["component"]]
                if s["status"] == "unavailable":
                    self.assertIsNone(s["distance"])
                    self.assertIsNone(item["message"])
                elif s["status"] == "unreliable":
                    self.assertIsNone(item["message"])
                else:
                    self.assertGreater(s["distance"], 0.0)
                    if s["band"] == "close":
                        self.assertIn("close to the references", item["message"])
                        self.assertEqual(item["hints"], [])
                    elif s["band"] == "within":
                        self.assertIn("similar to the references", item["message"])
                    else:
                        self.assertNotIn("close", item["message"])
        return fb

    def test_known_thank_you_leave_one_out(self):
        h = self.ty["hands"]["right"]
        self.assertTrue(h["self_excluded"])
        self.assertEqual(h["n_usable_references"], 18)
        self.assertTrue(all(c["status"] == "assessed" for c in h["components"].values()))
        self.assertTrue(all(c["band"] in ("close", "within") for c in h["components"].values()))
        self._consistent(self.ty)

    def test_other_sign_flagged(self):
        h = self.other["hands"]["right"]
        self.assertFalse(h["self_excluded"])
        bands = [c["band"] for c in h["components"].values()]
        self.assertGreaterEqual(bands.count("outside"), 2)
        self.assertTrue(all(c["status"] == "unavailable"
                            for c in self.other["hands"]["left"]["components"].values()))
        self.assertTrue(any("both hands" in n["note"] for n in self.other["capture_notes"]))
        self._consistent(self.other)

    def test_single_component_unavailable(self):
        comps = self.ori_na["hands"]["right"]["components"]
        self.assertEqual(comps["orientation"]["status"], "unavailable")
        self.assertIsNone(comps["orientation"]["distance"])
        for c in ("handshape", "location", "movement"):
            self.assertEqual(comps[c]["status"], "assessed")
        self._consistent(self.ori_na)

    def test_missing_hand_landmarks(self):
        raw = self.load(LM / "55. Thank you/MVI_9986.npz")
        raw = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in raw.items()}
        T = len(raw["right_present"])
        drop = np.zeros(T, bool)
        drop[::2] = True                     # every other frame missing ...
        drop[8:20] = True                    # ... plus a long gap
        raw["right_present"][drop] = False
        raw["right_hand"][drop] = np.nan
        raw["right_hand_world"][drop] = np.nan
        r = self.assess(raw, BANK)[0]
        statuses = {c["status"] for c in r["hands"]["right"]["components"].values()}
        self.assertTrue(statuses <= {"unreliable", "unavailable"}, statuses)
        fb = self._consistent(r)
        self.assertTrue(all(i["message"] is None for i in fb["hands"]["right"]["components"]))
        self.assertTrue(any(n["hand"] == "right" for n in r["capture_notes"]))

    def test_reproducible(self):
        again = self.assess(self.load(LM / "55. Thank you/MVI_9986.npz"), BANK)[0]
        self.assertEqual(json.dumps(again, sort_keys=True), json.dumps(self.ty, sort_keys=True))

    def test_params_must_match_reference_distribution(self):
        with self.assertRaises(ValueError):
            self.assess(self.load(LM / "55. Thank you/MVI_9986.npz"), BANK,
                        compare_params={"window": 0.1})


if __name__ == "__main__":
    unittest.main()
