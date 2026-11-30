"""Review feedback fixes (2026-11-29): 9-way 'Recognised as', left-hand option removed,
body view data, display-only short-gap estimate. Decisions, scores and gates unchanged."""

import json
import re
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from app.comparison import MAX_FILL_GAP, POSE_POINTS, fill_short_gaps  # noqa: E402
from isl.cleaning import DEFAULT_PARAMS  # noqa: E402
from isl.feedback_policy import apply_policy  # noqa: E402
from test_feedback_policy import POLICY, analysis  # noqa: E402

SIGNS = ["Alright", "Good Morning", "Good afternoon", "Good evening", "Good night", "Hello",
         "How are you", "Pleased", "Thank you"]


def with_rec(a, top):
    rest = [s for s in SIGNS if s != top]
    return dict(a, recognition={"top": top, "ranking": [{"sign": s, "logit": 1.0 - 0.1 * i}
                                                        for i, s in enumerate([top] + rest)]})


NEEDS_DATA = unittest.skipUnless((ROOT / "models" / "tcn_v4_bundle" / "manifest.json").exists()
                                 and (ROOT / "landmarks" / "Greetings" / "48. Hello" / "MVI_9914.npz").exists(),
                                 "trained bundle or dataset landmarks missing")


class TestRecognitionPolicy(unittest.TestCase):
    def test_level1_recognised(self):
        r = apply_policy(with_rec(analysis(decision="ok", p=0.01), "Thank you"), POLICY)
        self.assertEqual(r["recognition"]["status"], "agrees")
        self.assertEqual(r["summary"]["level"], 1)
        self.assertTrue(r["summary"]["headline"].startswith("Recognised as 'Thank you'"))

    def test_level2_flagged(self):
        r = apply_policy(with_rec(analysis(), "Thank you"), POLICY)
        self.assertEqual(r["summary"]["level"], 2)
        self.assertTrue(r["summary"]["headline"].startswith("This looks like 'Thank you', but some parts look different"))

    def test_level3_other_sign_gates_but_keeps_component_numbers(self):
        a = analysis()
        plain, rec = apply_policy(a, POLICY), apply_policy(with_rec(a, "Hello"), POLICY)
        self.assertEqual(rec["recognition"]["status"], "other_sign")
        self.assertEqual(rec["summary"]["level"], 3)
        self.assertEqual(rec["summary"]["headline"], "This is not the 'Thank you' sign. It looks more like 'Hello'.")
        self.assertTrue(rec["sign_check"]["components_hidden"])        # hidden by default, "show anyway" still works
        self.assertEqual(json.dumps(plain["components"]), json.dumps(rec["components"]))

    def test_level3_low_match(self):
        r = apply_policy(with_rec(analysis(match_low=True), "Hello"), POLICY)
        self.assertEqual(r["summary"]["kind"], "check_sign")
        self.assertEqual(r["summary"]["level"], 3)
        self.assertTrue(r["sign_check"]["components_hidden"])

    def test_agrees_but_unsure(self):
        r = apply_policy(with_rec(analysis(match_low=True), "Thank you"), POLICY)
        self.assertEqual(r["recognition"]["status"], "agrees_unsure")

    def test_no_recognition_is_unchanged(self):
        r = apply_policy(analysis(decision="ok", p=0.01), POLICY)
        self.assertIsNone(r["recognition"])
        self.assertTrue(r["summary"]["headline"].startswith("Recognised as 'Thank you'"))


class FakeRefs:
    margin = 0.10
    def highest(self, sign, hand):
        return -0.24


class TestHandHeightPolicy(unittest.TestCase):
    def run_policy(self, right, left=-0.1, usable=(True, True), two=True):
        a = analysis(decision="ok", p=0.01, usable=usable, two_handed=two)
        a["hand_peaks"] = {"right": right, "left": left, "right_frame": 12, "left_frame": 12}
        return apply_policy(a, POLICY, None, FakeRefs())

    def test_flag_only_beyond_margin(self):
        self.assertEqual(self.run_policy(-0.33)["hand_height"][0]["status"], "ok")     # 0.09 above: inside margin
        r = self.run_policy(-0.40)
        h = r["hand_height"][0]
        self.assertEqual((h["hand"], h["status"]), ("dominant", "higher"))
        self.assertEqual(h["peak_time_s"], 0.8)
        self.assertIn("higher", h["message"])
        self.assertEqual(r["summary"]["level"], 2)
        self.assertIn("hand height", r["summary"]["headline"])

    def test_both_hands_and_one_handed_sign(self):
        r = self.run_policy(-0.40, -0.40)
        self.assertIn("hand height (both hands)", r["summary"]["headline"])
        self.assertEqual([h["hand"] for h in self.run_policy(-0.40, -0.40, two=False)["hand_height"]], ["dominant"])

    def test_unusable_hand_not_measured(self):
        h = self.run_policy(-0.40, usable=(False, True))["hand_height"][0]
        self.assertEqual(h["status"], "not_measured")

    def test_disabled_without_refs(self):
        a = analysis()
        a["hand_peaks"] = {"right": -0.9, "left": -0.9}
        self.assertEqual(apply_policy(a, POLICY)["hand_height"], [])

    def test_reference_file_and_validation(self):
        d = json.loads((ROOT / "configs" / "hand_height_reference.json").read_text())
        self.assertEqual(d["margin"], 0.10)
        self.assertLessEqual(d["validation"]["by_margin"]["0.10"]["rate"], 0.03)
        self.assertEqual(sorted(d["signs"]), sorted(SIGNS))


class TestGapFill(unittest.TestCase):
    def test_same_rule_as_model_cleaning(self):
        self.assertEqual(MAX_FILL_GAP, DEFAULT_PARAMS["max_gap_frames"])

    def test_fills_short_internal_gaps_only(self):
        p = lambda v: [[v, v]] * 21  # noqa: E731
        frames = [None, p(0.0), None, None, p(0.3), None, p(1.0)] + [None] * 6 + [p(0.5), None]
        est = fill_short_gaps(frames)
        self.assertEqual(len(est), len(frames))
        self.assertIsNone(est[0])                                  # before the first detection
        self.assertAlmostEqual(est[2][0][0], 0.1)
        self.assertAlmostEqual(est[3][0][0], 0.2)
        self.assertAlmostEqual(est[5][0][0], 0.65)
        self.assertTrue(all(e is None for e in est[7:13]))         # 6 frames > 5: stays empty
        self.assertIsNone(est[-1])                                 # after the last detection
        for f, e in zip(frames, est):                              # never overlaps a measured frame
            self.assertFalse(f is not None and e is not None)


@NEEDS_DATA
class TestComparisonBodyData(unittest.TestCase):
    """Real bundle + a fold-5 TRAINING-session recording (S3, Hello); needs torch."""

    @classmethod
    def setUpClass(cls):
        from app.service import analyze_landmark_file
        cls.lm = ROOT / "landmarks" / "Greetings" / "48. Hello" / "MVI_9914.npz"
        cls.r = analyze_landmark_file(cls.lm, "Hello")

    def test_recognition_present_and_ranked(self):
        rec = self.r["recognition"]
        self.assertEqual(sorted(rec["ranking"]), sorted(SIGNS))
        self.assertEqual(rec["top_sign"], rec["ranking"][0])
        self.assertEqual(rec["chosen_sign"], "Hello")

    def test_pose_and_estimates(self):
        c = self.r["comparison"]
        z = np.load(self.lm)
        for side in ("attempt", "reference"):
            s = c[side]
            self.assertEqual(s["pose_points"], POSE_POINTS)
            self.assertEqual(len(s["pose"]), s["n_frames"])
            self.assertGreater(s["body"]["shoulder_width_px"], 0)
            for role in ("dominant", "nondominant"):
                self.assertEqual(len(s["hands_estimated"][role]), s["n_frames"])
        dom, est = c["attempt"]["hands"]["dominant"], c["attempt"]["hands_estimated"]["dominant"]
        for t in range(len(dom)):                                  # measured points still untouched
            present = bool(z["right_present"][t]) and np.isfinite(z["right_hand"][t, :, :2]).all()
            self.assertEqual(dom[t] is not None, present)
            self.assertFalse(dom[t] is not None and est[t] is not None)


class TestFrontend(unittest.TestCase):
    def setUp(self):
        self.html = (ROOT / "web" / "index.html").read_text()
        self.js = (ROOT / "web" / "app.js").read_text()

    def test_left_hand_option_removed(self):
        self.assertNotIn('id="mirrored"', self.html)
        self.assertNotIn("left hand", self.html.lower())
        self.assertNotIn('$("mirrored")', self.js)

    def test_recognised_as_and_body_view(self):
        self.assertIn("Recognised as “${r.sign}”", self.js)
        self.assertIn("“${r.sign}”, with differences", self.js)
        self.assertIn("Not “${r.sign}”", self.js)
        self.assertIn("heightRow", self.js)
        for i in ("svg-body-you", "svg-body-ref", "svg-body-both", "view-pick"):
            self.assertIn(f'id="{i}"', self.html)
        self.assertIsNone(re.search(r"\bcorrect", self.js.lower()))


if __name__ == "__main__":
    unittest.main()
