"""Display policy and result schema (pure Python; synthetic analysis dicts)."""

import copy
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from isl.feedback_policy import FORBIDDEN_WORDS, apply_policy  # noqa: E402

POLICY = json.loads((ROOT / "configs" / "app.json").read_text())["policy"]
TARGETS = [f"{r}.{c}" for r in ("dominant", "nondominant") for c in ("handshape", "location", "movement", "orientation")]


def analysis(sign="Thank you", two_handed=True, decision="error", p=0.97, usable=(True, True), match_low=False):
    q = lambda ok: {"usable": ok, "reasons": [] if ok else ["only 3 valid frames in active range"],  # noqa: E731
                    "active_coverage": 0.9 if ok else 0.1, "active_range": [5, 30],
                    "segments": [["rest", 0, 4], ["move", 5, 30], ["rest", 31, 40]]}
    return {"sign": sign, "fps": 15.0, "n_frames": 41, "pose_coverage": 0.99,
            "hand_quality": {"dominant": q(usable[0]), "nondominant": q(usable[1])},
            "signing_detected": True, "active_range_frames": [5, 30],
            "segments_dominant": [["rest", 0, 4], ["move", 5, 30], ["rest", 31, 40]],
            "targets": {t: {"calibrated": True, "decision": decision, "probability": p, "score": 3.0,
                            "logit": 3.0, "peak_frame": 18} for t in TARGETS},
            "sign_check": {"probability": 0.02 if match_low else 0.95, "below_threshold": match_low, "score": 0.0},
            "two_handed_sign": two_handed}


def by(comps, role, comp):
    return next(c for c in comps if c["hand"] == role and c["component"] == comp)


class TestPolicy(unittest.TestCase):
    def test_location_and_movement_never_shown(self):
        for dec in ("error", "uncertain", "ok"):
            comps = apply_policy(analysis(decision=dec, p=0.99), POLICY)["components"]
            for role in ("dominant", "nondominant"):
                for comp in ("location", "movement"):
                    c = by(comps, role, comp)
                    self.assertEqual(c["status"], "not_assessable")
                    self.assertIsNone(c["probability"])
                    self.assertIsNone(c["decision"])
                    self.assertTrue(c["reason"])

    def test_handshape_orientation_experimental_with_peak_only_for_difference(self):
        comps = apply_policy(analysis(decision="error"), POLICY)["components"]
        c = by(comps, "dominant", "handshape")
        self.assertEqual((c["status"], c["decision"]), ("experimental", "possible_difference"))
        self.assertAlmostEqual(c["peak_time_s"], 18 / 15, places=2)
        for dec, word in (("uncertain", "unclear"), ("ok", "no_difference_detected")):
            c = by(apply_policy(analysis(decision=dec), POLICY)["components"], "dominant", "orientation")
            self.assertEqual(c["decision"], word)
            self.assertIsNone(c["peak_time_s"])

    def test_nondominant_not_analysed_when_inactive_in_reference_recordings(self):
        comps = apply_policy(analysis(sign="Hello", two_handed=False), POLICY)["components"]
        for comp in ("handshape", "orientation"):
            c = by(comps, "nondominant", comp)
            self.assertEqual(c["status"], "not_applicable")              # policy unchanged
            self.assertIsNone(c["probability"])
            reason = c["reason"].lower()
            self.assertIn("reference recordings", reason)
            self.assertIn("not trained", reason)
            for w in ("one-handed", "two-handed", "one handed", "two handed"):
                self.assertNotIn(w, reason)                             # no linguistic classification
        self.assertEqual(by(comps, "dominant", "handshape")["status"], "experimental")

    def test_unusable_hand_not_assessable(self):
        res = apply_policy(analysis(usable=(False, True)), POLICY)
        c = by(res["components"], "dominant", "handshape")
        self.assertEqual(c["status"], "not_assessable")
        self.assertIn("not visible clearly enough", c["reason"])
        self.assertEqual(by(res["components"], "nondominant", "handshape")["status"], "experimental")
        self.assertTrue(any("dominant hand was not visible" in w for w in res["warnings"]))

    def test_uncalibrated_target_not_assessable(self):
        a = analysis()
        a["targets"]["dominant.handshape"].update(calibrated=False, decision=None, probability=None)
        self.assertEqual(by(apply_policy(a, POLICY)["components"], "dominant", "handshape")["status"],
                         "not_assessable")

    def test_low_sign_match_gates_but_keeps_results_available(self):
        self.assertEqual(POLICY["low_sign_match"], "gate")
        res = apply_policy(analysis(match_low=True), POLICY)
        sc = res["sign_check"]
        self.assertEqual((sc["status"], sc["action"], sc["components_hidden"]), ("uncertain_match", "gate", True))
        self.assertIn("may be meaningless", sc["message"])
        self.assertTrue(res["warnings"])
        # not a permanent rejection: the component results are still in the result, on request
        self.assertEqual(by(res["components"], "dominant", "handshape")["status"], "experimental")

    def test_good_sign_match_not_gated_and_warn_policy_still_supported(self):
        sc = apply_policy(analysis(match_low=False), POLICY)["sign_check"]
        self.assertEqual((sc["status"], sc["action"], sc["components_hidden"], sc["message"]),
                         ("consistent", None, False, None))
        warn = dict(POLICY, low_sign_match="warn")
        sc = apply_policy(analysis(match_low=True), warn)["sign_check"]
        self.assertEqual((sc["action"], sc["components_hidden"]), ("warn", False))

    def test_checks_description_on_experimental_cards(self):
        comps = apply_policy(analysis(), POLICY)["components"]
        self.assertIn("bent", by(comps, "dominant", "handshape")["checks"])
        self.assertIn("palm", by(comps, "dominant", "orientation")["checks"])

    def test_messages_never_judge(self):
        expected = {"error": "from the reference signer", "uncertain": "could not tell",   # readable wording
                    "ok": "looks like the reference"}
        for dec in ("error", "uncertain", "ok"):
            for c in apply_policy(analysis(decision=dec), POLICY)["components"]:
                if c["message"]:
                    self.assertIn(expected[dec], c["message"])
                    for w in FORBIDDEN_WORDS:
                        self.assertNotIn(w, c["message"].lower())
                if c["checks"] and c["status"] == "experimental":
                    for w in FORBIDDEN_WORDS:
                        self.assertNotIn(w, c["checks"].lower())

    def test_policy_does_not_modify_analysis(self):
        a = analysis()
        before = copy.deepcopy(a)
        apply_policy(a, POLICY)
        self.assertEqual(a, before)


class TestSpeedCheck(unittest.TestCase):
    def with_tempo(self, ratio, span=(5, 30), ref=26):
        a = analysis()
        a["tempo"] = {"ratio": ratio, "status": "ignored", "attempt_frames": list(span), "reference_frames": ref}
        return a

    def test_normal_speed_shows_results(self):
        r = apply_policy(self.with_tempo(1.0), POLICY)
        self.assertEqual(r["speed"]["status"], "ok")
        self.assertIsNone(r["speed"]["message"])
        self.assertFalse(r["speed"]["components_hidden"])

    def test_too_fast_gates_with_message(self):
        r = apply_policy(self.with_tempo(0.4, span=(5, 14), ref=26), POLICY)
        s = r["speed"]
        self.assertEqual(s["status"], "too_fast")
        self.assertTrue(s["components_hidden"])
        self.assertIn("faster", s["message"])
        self.assertIn("normal pace", s["message"])
        self.assertIn(s["message"], r["warnings"])
        self.assertEqual(s["attempt_s"], round(10 / 15, 2))
        self.assertEqual(s["reference_s"], round(26 / 15, 2))
        for w in FORBIDDEN_WORDS:
            self.assertNotIn(w, s["message"].lower())

    def test_too_slow_and_unknown(self):
        self.assertEqual(apply_policy(self.with_tempo(2.0, span=(5, 56)), POLICY)["speed"]["status"], "too_slow")
        r = apply_policy(analysis(), POLICY)                     # no tempo (v3 bundle): nothing changes
        self.assertEqual(r["speed"]["status"], "unknown")
        self.assertFalse(r["speed"]["components_hidden"])


class TestRedesign(unittest.TestCase):
    def test_weak_flag_is_not_reported_as_difference(self):
        r = apply_policy(analysis(decision="error", p=0.2), POLICY)
        hs = by(r["components"], "dominant", "handshape")
        self.assertEqual(hs["decision"], "unclear")
        self.assertIsNone(hs["peak_time_s"])
        self.assertEqual(r["summary"]["kind"], "clear")

    def test_summary_flagged_and_reference_time(self):
        a = analysis(decision="error", p=0.9)
        a["alignment_to_template"] = [float(i) * 0.5 for i in range(41)]
        r = apply_policy(a, POLICY)
        hs = by(r["components"], "dominant", "handshape")
        self.assertEqual(hs["reference_time_s"], round(18 * 0.5 / 15, 2))
        self.assertEqual(r["summary"]["kind"], "flagged")
        self.assertIn("closer look", r["summary"]["headline"])
        self.assertIn("Not checked yet: movement, and hand position other than height.", r["summary"]["lines"])

    def test_summary_clear_and_gates(self):
        self.assertEqual(apply_policy(analysis(decision="ok", p=0.01), POLICY)["summary"]["kind"], "clear")
        self.assertEqual(apply_policy(analysis(match_low=True), POLICY)["summary"]["kind"], "check_sign")
        a = analysis()
        a["tempo"] = {"ratio": 0.4, "attempt_frames": [5, 14], "reference_frames": 26}
        self.assertEqual(apply_policy(a, POLICY)["summary"]["kind"], "check_speed")

    def test_summary_wording(self):
        for kw in ({}, {"decision": "ok"}, {"match_low": True}):
            s = apply_policy(analysis(**kw), POLICY)["summary"]
            text = (s["headline"] + " " + " ".join(s["lines"])).lower()
            for w in FORBIDDEN_WORDS:
                self.assertNotIn(w, text)


class TestResultSchema(unittest.TestCase):
    def setUp(self):
        from app import service
        self.service = service

        class FakeBundle:
            manifest = {"model": "tcn_v3", "name": "tcn_v3_bundle", "scheme": "loso6", "fold": 5,
                        "members": [{"seed": 0}, {"seed": 1}, {"seed": 2}], "evaluation": "report"}
        self.bundle = FakeBundle()
        self.cfg = json.loads((ROOT / "configs" / "app.json").read_text())
        self.meta = {"filename": "a.mp4", "fps_in": 30.0, "frames_in": 82, "width_in": 1280, "height_in": 720,
                     "duration_s": 2.73, "converted": True, "mirrored": False, "frames_processed": 41,
                     "fps_processed": 15.0}

    def test_valid_result(self):
        r = self.service.build_result("j1", analysis(), self.meta, self.bundle, self.cfg, {"landmarks": "l.npz"})
        self.assertEqual(len(r["components"]), 8)
        self.assertEqual(r["quality"]["active_range_s"], [round(5 / 15, 2), round(31 / 15, 2)])
        self.assertEqual(r["segments"][1], {"label": "move", "start_s": 0.33, "end_s": 2.07})
        json.dumps(r)

    def test_schema_rejects_shown_location(self):
        from app.schemas import Component
        with self.assertRaises(Exception):
            Component(component="location", hand="dominant", status="experimental", decision="unclear",
                      probability=0.5, peak_time_s=None, message="m", reason=None)
        with self.assertRaises(Exception):
            Component(component="handshape", hand="dominant", status="not_assessable", decision="unclear",
                      probability=0.5, peak_time_s=None, message=None, reason="r")


class TestValidationAndErrors(unittest.TestCase):
    LIMITS = json.loads((ROOT / "configs" / "app.json").read_text())["limits"]
    SIGNS = ["Hello", "Thank you"]

    def code(self, fn, *a):
        from app.errors import AppError
        with self.assertRaises(AppError) as cm:
            fn(*a)
        return cm.exception

    def test_request_checks(self):
        from app.validation import check_request
        self.assertEqual(self.code(check_request, "Bye", "a.mp4", 10, self.SIGNS, self.LIMITS).code, "UNSUPPORTED_SIGN")
        self.assertEqual(self.code(check_request, "Hello", "a.txt", 10, self.SIGNS, self.LIMITS).code,
                         "INVALID_FILE_TYPE")
        e = self.code(check_request, "Hello", "a.MOV", 10 ** 9, self.SIGNS, self.LIMITS)
        self.assertEqual((e.code, e.http_status), ("FILE_TOO_LARGE", 413))
        check_request("Hello", "clip.MOV", 1000, self.SIGNS, self.LIMITS)

    def test_video_info_checks(self):
        from app.validation import check_video_info
        ok = {"fps": 30.0, "frames": 90, "width": 1280, "height": 720}
        self.assertAlmostEqual(check_video_info(ok, self.LIMITS), 3.0)
        for bad, code in ((dict(ok, fps=0), "VIDEO_UNREADABLE"), (dict(ok, frames=10), "VIDEO_TOO_SHORT"),
                          (dict(ok, frames=30 * 20), "VIDEO_TOO_LONG"), (dict(ok, width=200, height=150), "VIDEO_TOO_SMALL")):
            self.assertEqual(self.code(check_video_info, bad, self.LIMITS).code, code)

    def test_analysis_checks(self):
        from app.validation import check_analysis
        a = analysis()
        check_analysis(a, self.LIMITS)
        self.assertEqual(self.code(check_analysis, dict(a, pose_coverage=0.5), self.LIMITS).code, "NO_PERSON_DETECTED")
        self.assertEqual(self.code(check_analysis, dict(a, signing_detected=False), self.LIMITS).code,
                         "NO_SIGNING_DETECTED")

    def test_error_payload(self):
        from app.errors import HTTP_STATUS, LEARNER_MESSAGES, AppError
        self.assertEqual(set(HTTP_STATUS), set(LEARNER_MESSAGES))
        d = AppError("BUSY").to_dict()["error"]
        self.assertEqual(d["code"], "BUSY")
        with self.assertRaises(ValueError):
            AppError("NOT_A_CODE")

    def test_job_storage_and_cleanup(self):
        from app.storage import cleanup, new_job_dir
        import os
        with tempfile.TemporaryDirectory() as d:
            j1, p1 = new_job_dir(d)
            _, p2 = new_job_dir(d)
            self.assertTrue(p1.is_dir() and p1 != p2)
            old = time.time() - 3 * 3600
            os.utime(p1, (old, old))
            self.assertEqual(cleanup(d, max_age_hours=2), 1)
            self.assertFalse(p1.exists())
            self.assertTrue(p2.exists())


if __name__ == "__main__":
    unittest.main()
