"""Video conversion / capture tests. Need OpenCV, which only loads on compute
nodes of this HPC (skipped elsewhere)."""

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import cv2  # noqa: F401
    HAVE_CV2 = True
except Exception:
    HAVE_CV2 = False

from isl.video_io import target_size  # noqa: E402

PRE = ROOT / "preprocessed/Greetings/55. Thank you/MVI_9986.mp4"
ORIG = ROOT / "extracted/Greetings/55. Thank you/MVI_9986.MOV"


class TestSizes(unittest.TestCase):
    def test_target_size_matches_reference_format(self):
        self.assertEqual(target_size(1920, 1080), (640, 360))
        self.assertEqual(target_size(640, 360), (640, 360))
        self.assertEqual(target_size(1280, 720), (640, 360))
        self.assertEqual(target_size(640, 480), (640, 480))
        self.assertEqual(target_size(480, 640), (360, 480))


@unittest.skipUnless(HAVE_CV2, "OpenCV not importable on this node")
class TestVideoIO(unittest.TestCase):
    def test_resample_nearest_frame(self):
        from isl.video_io import resample_frames
        frames = [np.full((4, 4, 3), i, np.uint8) for i in range(68)]   # 25 fps, 2.72 s
        times = [i / 25 for i in range(68)]
        out = resample_frames(frames, times, (4, 4))
        self.assertEqual(len(out), 41)                                  # round(2.72 * 15)
        expected = [int(round(k / 15 * 25)) for k in range(41)]
        got = [int(f[0, 0, 0]) for f in out]
        # nearest frame (ties may go either way)
        self.assertTrue(all(abs(g - e) <= 1 for g, e in zip(got, expected)))
        self.assertTrue(all(abs(g / 25 - k / 15) <= 0.5 / 25 + 1e-9 for k, g in enumerate(got)))

    def test_flip(self):
        from isl.video_io import resample_frames
        f = np.zeros((2, 4, 3), np.uint8)
        f[:, 0] = 255
        out = resample_frames([f, f], [0, 1 / 15], (4, 2), flip=True)
        self.assertEqual(int(out[0][0, 3, 0]), 255)

    @unittest.skipUnless(PRE.exists(), "data missing")
    def test_reference_video_passes_through_unchanged(self):
        from isl.video_io import prepare_video
        with tempfile.TemporaryDirectory() as d:
            path, info = prepare_video(PRE, Path(d) / "x.mp4")
            self.assertEqual(Path(path), PRE)
            self.assertFalse(info["converted"])
            self.assertFalse((Path(d) / "x.mp4").exists())

    @unittest.skipUnless(ORIG.exists(), "data missing")
    def test_original_converted_like_ffmpeg(self):
        from isl.video_io import prepare_video, video_info
        with tempfile.TemporaryDirectory() as d:
            path, info = prepare_video(ORIG, Path(d) / "x.mp4")
            self.assertTrue(info["converted"])
            out = video_info(path)
            ref = video_info(PRE)
            self.assertEqual((out["width"], out["height"]), (ref["width"], ref["height"]))
            self.assertAlmostEqual(out["fps"], 15.0, places=2)
            self.assertLessEqual(abs(out["frames"] - ref["frames"]), 1)

    @unittest.skipUnless(PRE.exists(), "data missing")
    def test_record_from_file_source(self):
        from isl.video_io import record_webcam, video_info
        with tempfile.TemporaryDirectory() as d:
            path, info = record_webcam(Path(d) / "rec.mp4", seconds=1.0, camera=str(PRE),
                                       countdown=0, show=False)
            v = video_info(path)
            self.assertAlmostEqual(v["fps"], 15.0, places=2)
            self.assertIn(v["frames"], (15, 16))
            self.assertEqual((v["width"], v["height"]), (640, 360))


if __name__ == "__main__":
    unittest.main()
