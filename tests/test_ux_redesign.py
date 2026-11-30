"""UX redesign (2026-11-27): presentation-only additions. Decisions, scores and gates must be unchanged."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from isl.feedback_policy import MOMENT_WORDS, apply_policy, moment_phrase  # noqa: E402
from test_feedback_policy import POLICY, analysis, by  # noqa: E402


NEEDS_DATA = unittest.skipUnless((ROOT / "models" / "tcn_v4_bundle" / "manifest.json").exists()
                                 and (ROOT / "landmarks" / "Greetings" / "48. Hello" / "MVI_9914.npz").exists(),
                                 "trained bundle or dataset landmarks missing")


class TestMomentWords(unittest.TestCase):
    def test_thirds_of_signing_window(self):
        self.assertEqual(moment_phrase(5, (5, 35)), MOMENT_WORDS[0])
        self.assertEqual(moment_phrase(20, (5, 35)), MOMENT_WORDS[1])
        self.assertEqual(moment_phrase(35, (5, 35)), MOMENT_WORDS[2])
        for bad in ((2, (5, 35)), (40, (5, 35)), (None, (5, 35)), (10, None), (5, (5, 5))):
            self.assertIsNone(moment_phrase(*bad))

    def test_message_and_summary_use_words_exact_time_kept(self):
        r = apply_policy(analysis(decision="error", p=0.9), POLICY)
        hs = by(r["components"], "dominant", "handshape")
        self.assertEqual(hs["moment"], "in the middle of the sign")              # frame 18 of 5..30
        self.assertTrue(hs["message"].startswith("In the middle of the sign, "))
        self.assertAlmostEqual(hs["peak_time_s"], 18 / 15, places=2)             # exact time still there
        self.assertIn("in the middle of the sign", r["summary"]["headline"])
        self.assertNotIn(" s,", hs["message"])

    def test_decisions_unchanged_by_presentation(self):
        for dec, p in (("error", 0.9), ("error", 0.2), ("uncertain", 0.5), ("ok", 0.01)):
            r = apply_policy(analysis(decision=dec, p=p), POLICY)
            for c in r["components"]:
                if c["status"] == "experimental":
                    self.assertEqual(c["probability"], round(p, 3))
                    if c["decision"] != "possible_difference":
                        self.assertIsNone(c["moment"])

    def test_speed_range_reported_from_config(self):
        a = analysis()
        a["tempo"] = {"ratio": 1.0, "attempt_frames": [5, 30], "reference_frames": 26}
        self.assertEqual(apply_policy(a, POLICY)["speed"]["range"], POLICY["speed"]["range"])


@NEEDS_DATA
class TestComparisonData(unittest.TestCase):
    """Real bundle + a fold-5 TRAINING-session recording (S3, Hello); needs torch."""

    @classmethod
    def setUpClass(cls):
        from app.service import get_bundle
        from isl.landmarks_io import load_landmarks
        from isl.model.infer import analyze_landmarks
        cls.bundle = get_bundle()
        cls.lm = ROOT / "landmarks" / "Greetings" / "48. Hello" / "MVI_9914.npz"
        cls.analysis = analyze_landmarks(cls.bundle, load_landmarks(cls.lm), "Hello")

    def test_comparison_contents(self):
        from app.comparison import build_comparison
        c = build_comparison(self.analysis, self.bundle, self.lm)
        self.assertIsNotNone(c)
        z = np.load(self.lm)
        n = len(z["pose_present"])
        self.assertEqual(c["attempt"]["n_frames"], n)
        self.assertEqual(len(c["alignment"]), n)
        tpl = self.bundle.templates[self.bundle.sign_index("Hello")]
        self.assertEqual(c["reference"]["n_frames"], len(tpl["X"]))           # template frames = reference clip frames
        self.assertLessEqual(max(c["alignment"]), c["reference"]["n_frames"] - 1)
        dom = c["attempt"]["hands"]["dominant"]
        for t in range(n):                                                    # missing stays missing, never filled
            present = bool(z["right_present"][t]) and np.isfinite(z["right_hand"][t, :, :2]).all()
            self.assertEqual(dom[t] is not None, present)
            if dom[t] is not None:
                self.assertEqual(len(dom[t]), 21)
        json.dumps(c)

    def test_result_validates_and_model_fields_unchanged(self):
        from app.service import analyze_landmark_file
        r = analyze_landmark_file(self.lm, "Hello")
        self.assertIsNotNone(r["comparison"])
        from app.service import get_height_refs, get_hint_refs
        from app.settings import app_config
        plain = apply_policy(self.analysis, app_config()["policy"], get_hint_refs(), get_height_refs())
        for key in ("components", "sign_check", "speed", "summary"):           # identical with or without the drawing data
            self.assertEqual(json.loads(json.dumps(r[key])), json.loads(json.dumps(plain[key])), key)

    def test_failure_returns_none(self):
        from app.comparison import build_comparison
        self.assertIsNone(build_comparison(dict(self.analysis, alignment_to_template=None), self.bundle, self.lm))
        self.assertIsNone(build_comparison(self.analysis, self.bundle, ROOT / "does_not_exist.npz"))
        self.assertIsNone(build_comparison(dict(self.analysis, alignment_to_template=[0.0, 1.0]), self.bundle, self.lm))


if __name__ == "__main__":
    unittest.main()
