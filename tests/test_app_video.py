"""Phase 0 end-to-end: video -> preprocessing -> MediaPipe -> tcn_v3 -> policy -> result.
Needs OpenCV + MediaPipe (compute node). Uses fold-5 TRAINING-session clips only."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import cv2  # noqa: F401
    import mediapipe  # noqa: F401
    import torch
    torch.set_num_threads(4)
    HAVE_MP = True
except Exception:          # login node: libGL missing
    HAVE_MP = False

MANIFEST = ROOT / "models" / "tcn_v3_bundle" / "manifest.json"
PREP = ROOT / "preprocessed/Greetings/55. Thank you/MVI_0006.mp4"       # S4: training session of fold 5
ORIG = ROOT / "extracted/Greetings/55. Thank you/MVI_0006.MOV"
LM = ROOT / "landmarks/Greetings/55. Thank you/MVI_0006.npz"


def write_video(path, frames, fps=30.0, size=(640, 360)):
    import cv2
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for k in range(frames):
        img = np.full((size[1], size[0], 3), 40 + (k % 50), np.uint8)
        w.write(img)
    w.release()


@unittest.skipUnless(HAVE_MP and MANIFEST.exists() and PREP.exists(), "needs MediaPipe (compute node) and data")
class TestVideoEndToEnd(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_preprocessed_clip_reproduces_stored_landmarks(self):
        from app.service import analyze_landmark_file, analyze_video
        from isl.landmarks_io import load_landmarks
        job_id, job_dir, res = analyze_video(PREP, "Thank you", jobs_root=self.root)
        self.assertTrue((job_dir / "result.json").exists())
        self.assertFalse(res["video"]["converted"])                 # already 15 fps, 640x360
        new, old = load_landmarks(job_dir / "landmarks.npz"), load_landmarks(LM)
        for k in ("pose", "left_hand", "right_hand"):
            np.testing.assert_allclose(new[k], old[k], atol=1e-4, equal_nan=True, err_msg=k)
        ref = analyze_landmark_file(LM, "Thank you")
        self.assertEqual([(c["status"], c["decision"]) for c in res["components"]],
                         [(c["status"], c["decision"]) for c in ref["components"]])

    @unittest.skipUnless(ORIG.exists(), "original camera file missing")
    def test_original_camera_file_is_converted_and_analysed(self):
        from app.service import analyze_video
        _, job_dir, res = analyze_video(ORIG, "Thank you", jobs_root=self.root)
        self.assertTrue(res["video"]["converted"])
        self.assertEqual(res["video"]["fps_processed"], 15.0)
        self.assertGreater(res["video"]["width_in"], 1000)
        self.assertEqual(len(res["components"]), 8)
        self.assertEqual(json.loads((job_dir / "result.json").read_text())["job_id"], res["job_id"])

    def test_mirrored_flag_is_recorded(self):
        from app.service import analyze_video
        _, _, res = analyze_video(PREP, "Thank you", mirrored=True, jobs_root=self.root)
        self.assertTrue(res["video"]["mirrored"])
        self.assertTrue(res["video"]["converted"])                  # flipping forces a re-encode

    def test_hard_errors(self):
        from app.errors import AppError
        from app.service import analyze_video
        cases = []
        empty = self.root / "empty.mp4"
        write_video(empty, frames=60)                               # 2 s, no person
        cases.append((empty, "NO_PERSON_DETECTED"))
        short = self.root / "short.mp4"
        write_video(short, frames=10)
        cases.append((short, "VIDEO_TOO_SHORT"))
        junk = self.root / "junk.mp4"
        junk.write_bytes(b"this is not a video" * 100)
        cases.append((junk, "VIDEO_UNREADABLE"))
        for path, code in cases:
            with self.assertRaises(AppError) as cm:
                analyze_video(path, "Hello", jobs_root=self.root / "jobs")
            self.assertEqual(cm.exception.code, code, path.name)
        with self.assertRaises(AppError) as cm:
            analyze_video(PREP, "Goodbye", jobs_root=self.root / "jobs")
        self.assertEqual(cm.exception.code, "UNSUPPORTED_SIGN")
        errors = list((self.root / "jobs").glob("*/error.json"))
        self.assertEqual(len(errors), 3)                            # unsupported sign fails before a job exists


if __name__ == "__main__":
    unittest.main()
