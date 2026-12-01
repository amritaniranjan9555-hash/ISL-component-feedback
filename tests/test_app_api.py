"""Phase 1: FastAPI routes and static frontend (FastAPI TestClient, needs httpx).
The end-to-end upload uses a fold-5 TRAINING-session clip and needs MediaPipe
(compute node); all other tests run anywhere."""

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import httpx  # noqa: F401
    import torch
    torch.set_num_threads(4)
    from fastapi.testclient import TestClient
    HAVE_DEPS = True
except ImportError:
    HAVE_DEPS = False
try:
    import cv2  # noqa: F401
    import mediapipe  # noqa: F401
    HAVE_MP = True
except Exception:
    HAVE_MP = False

MANIFEST = ROOT / "models" / "tcn_v3_bundle" / "manifest.json"
CLIP = ROOT / "preprocessed/Greetings/55. Thank you/MVI_0006.mp4"         # S4: training session of fold 5


@unittest.skipUnless(HAVE_DEPS and MANIFEST.exists(), "httpx/torch or model bundle missing")
class TestApi(unittest.TestCase):
    def setUp(self):
        from app import main, service
        self.main, self.service = main, service
        self.tmp = tempfile.TemporaryDirectory()
        self.jobs = Path(self.tmp.name) / "jobs"
        self.app = main.create_app(jobs_root=self.jobs)
        self.client = TestClient(self.app)

    def tearDown(self):
        self.tmp.cleanup()

    def post(self, name="clip.mp4", data=b"0" * 100, sign="Thank you", mirrored="false"):
        return self.client.post("/api/analyze", data={"sign": sign, "mirrored": mirrored},
                                files={"video": (name, data, "video/mp4")})

    # ---- read-only routes -------------------------------------------------
    def test_health(self):
        r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        from app.settings import bundle_path
        expected = json.loads(bundle_path().read_text())["model"]          # the configured bundle
        self.assertEqual(r.json()["model"], expected)

    def test_signs_and_policy(self):
        d = self.client.get("/api/signs").json()
        self.assertEqual(len(d["signs"]), 9)
        self.assertEqual({s["name"] for s in d["signs"] if s["two_handed"]}, {"Thank you", "How are you", "Alright"})
        self.assertEqual(d["components"]["location"]["display"], "not_assessable")
        self.assertEqual(d["components"]["movement"]["display"], "not_assessable")
        self.assertEqual(d["components"]["handshape"]["display"], "experimental")
        self.assertEqual(d["model"]["status"], "experimental")
        self.assertTrue(d["disclaimer"] and d["limitations"])

    def test_frontend_served(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("Experimental prototype", r.text)
        for f in ("app.js", "style.css"):
            self.assertEqual(self.client.get(f"/static/{f}").status_code, 200)

    def test_frontend_never_judges(self):
        for f in ("index.html", "app.js"):
            text = (ROOT / "web" / f).read_text().lower()
            for w in ("correct", "wrong", "mistake"):
                self.assertIsNone(re.search(r"\b" + w, text), f"{w!r} in web/{f}")
        js = (ROOT / "web" / "app.js").read_text()
        self.assertNotIn("innerHTML", js)                            # server text only via textContent

    def test_frontend_card_wording_and_gate(self):
        js = (ROOT / "web" / "app.js").read_text()
        html = (ROOT / "web" / "index.html").read_text()
        for old in ("No difference noticed", "Possible difference noticed", "Model probability of a difference",
                    "meter"):
            self.assertNotIn(old, js, old)
        self.assertIn("No difference found", js)                     # redesign 2026-11-22 labels
        self.assertIn("Have a closer look", js)
        # learner UI 2026-12-01: the score is shown once, only in the collapsed developer section
        self.assertIn("Technical details (for teachers and developers)", html)
        self.assertEqual(js.count("c.probability"), 1)
        self.assertLess(js.index("function renderDevParts"), js.index("c.probability"))
        # gate: hidden by default; "More information" explains why; the learner can still choose to see it
        self.assertIn("More information", html)
        self.assertNotIn("Show the hand feedback anyway", html)
        self.assertIn("Show the feedback anyway", html)
        self.assertIn("may not be meaningful", js)
        self.assertIn('r.sign_check.action === "gate"', js)
        self.assertIn("sp.components_hidden", js)
        self.assertIn('$("feedback").hidden = !!g;', js)
        self.assertIn('id="feedback"', html)
        # hints and tips are rendered as plain text, the hint note inside "Technical details"
        self.assertIn('for (const h of c.hints) body.append(el("p", null, h));', js)
        self.assertIn('if (c.hint_note) tech.append(el("p", null, c.hint_note));', js)
        # location and movement are listed as not checked, never as feedback rows
        self.assertIn("Movement and hand position (other than height) are not checked yet", html)
        self.assertIn('const want = ["handshape", "orientation"];', js)
        self.assertIn("Feedback may be inaccurate and is not validated teaching advice.", html)

    def test_frontend_has_no_handedness_labels(self):
        """Handedness is measured in our recordings, not a linguistic class: never shown as a sign label."""
        for f in ("index.html", "app.js"):
            text = (ROOT / "web" / f).read_text().lower()
            for w in ("two hands", "two-handed", "one-handed", "one hand)"):
                self.assertNotIn(w, text, f"{w!r} in web/{f}")
        self.assertIn('el("span", null, s.name)', (ROOT / "web" / "app.js").read_text())   # sign chips: plain name

    # ---- errors -----------------------------------------------------------
    def test_request_errors(self):
        r = self.post(sign="Goodbye")
        self.assertEqual((r.status_code, r.json()["error"]["code"]), (400, "UNSUPPORTED_SIGN"))
        r = self.post(name="notes.txt")
        self.assertEqual((r.status_code, r.json()["error"]["code"]), (415, "INVALID_FILE_TYPE"))
        r = self.client.post("/api/analyze", data={"mirrored": "false"},
                             files={"video": ("a.mp4", b"0", "video/mp4")})
        self.assertEqual(r.status_code, 422)                         # missing sign field

    def test_file_too_large_is_cut_off(self):
        cfg = json.loads((ROOT / "configs" / "app.json").read_text())
        cfg["limits"]["max_bytes"] = 1000
        with mock.patch.object(self.main, "app_config", return_value=cfg), \
                mock.patch.object(self.service, "analyze_video") as av:
            r = self.post(data=b"0" * 5000)
        self.assertEqual((r.status_code, r.json()["error"]["code"]), (413, "FILE_TOO_LARGE"))
        av.assert_not_called()
        self.assertFalse(self.app.state.lock.locked())

    def test_busy(self):
        self.app.state.lock.acquire()
        try:
            r = self.post()
            self.assertEqual((r.status_code, r.json()["error"]["code"]), (429, "BUSY"))
        finally:
            self.app.state.lock.release()

    def test_model_unavailable(self):
        from app.errors import AppError
        with mock.patch.object(self.service, "get_bundle", side_effect=AppError("MODEL_UNAVAILABLE", "test")):
            self.assertEqual(self.client.get("/api/health").status_code, 503)
            r = self.client.get("/api/signs")
            self.assertEqual((r.status_code, r.json()["error"]["code"]), (503, "MODEL_UNAVAILABLE"))

    def test_service_error_is_returned_and_lock_released(self):
        from app.errors import AppError
        with mock.patch.object(self.service, "analyze_video", side_effect=AppError("NO_PERSON_DETECTED")):
            r = self.post()
        self.assertEqual((r.status_code, r.json()["error"]["code"]), (422, "NO_PERSON_DETECTED"))
        self.assertIn("message", r.json()["error"])
        self.assertFalse(self.app.state.lock.locked())

    def test_upload_reaches_service_and_temp_file_is_removed(self):
        seen = {}

        def fake(path, sign, mirrored=False, filename=None, jobs_root=None):
            seen.update(path=Path(path), size=Path(path).stat().st_size, sign=sign, mirrored=mirrored,
                        filename=filename, jobs_root=jobs_root)
            return "j", Path("."), {"ok": True}
        with mock.patch.object(self.service, "analyze_video", side_effect=fake):
            r = self.post(name="My Clip.MOV", data=b"x" * 3000, mirrored="true")
        self.assertEqual(r.status_code, 200)
        self.assertEqual((seen["size"], seen["sign"], seen["mirrored"], seen["filename"]),
                         (3000, "Thank you", True, "My Clip.MOV"))
        self.assertEqual(seen["jobs_root"], self.jobs)
        self.assertFalse(seen["path"].exists())                      # temporary upload deleted

    def test_job_result_route(self):
        self.assertEqual(self.client.get("/api/jobs/../../etc/passwd/result").status_code, 404)
        self.assertEqual(self.client.get("/api/jobs/not-a-job/result").status_code, 404)
        jid = "20261121-120000-abcdef12"
        self.assertEqual(self.client.get(f"/api/jobs/{jid}/result").status_code, 404)
        (self.jobs / jid).mkdir(parents=True)
        (self.jobs / jid / "result.json").write_text(json.dumps({"job_id": jid}))
        self.assertEqual(self.client.get(f"/api/jobs/{jid}/result").json(), {"job_id": jid})

    # ---- end to end (compute node) ---------------------------------------
    @unittest.skipUnless(HAVE_MP and CLIP.exists(), "needs MediaPipe (compute node)")
    def test_end_to_end_upload(self):
        r = self.post(name="attempt.mp4", data=CLIP.read_bytes())
        self.assertEqual(r.status_code, 200, r.text[:300])
        res = r.json()
        from app.schemas import Result
        Result(**res)
        comps = {(c["hand"], c["component"]): c for c in res["components"]}
        for hand in ("dominant", "nondominant"):
            for comp in ("location", "movement"):
                self.assertEqual(comps[(hand, comp)]["status"], "not_assessable")
                self.assertIsNone(comps[(hand, comp)]["probability"])
        self.assertEqual(comps[("dominant", "handshape")]["status"], "experimental")
        again = self.client.get(f"/api/jobs/{res['job_id']}/result")
        self.assertEqual(again.json(), res)
        self.assertFalse(self.app.state.lock.locked())


if __name__ == "__main__":
    unittest.main()
