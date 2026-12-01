#!/usr/bin/env python3
"""
Record an ISL attempt on a LOCAL machine with a webcam (only OpenCV needed),
then copy the file to the HPC for processing.

    pip install opencv-python numpy          # on your laptop, if needed
    python record_attempt.py --seconds 4 --out thank_you_attempt1.mp4
    scp thank_you_attempt1.mp4 <user>@<hpc>:<repo root>/attempts/
    # on the HPC:
    srun -p rtx --cpus-per-task=4 --mem=8G --time=00:15:00 \
        python scripts/isl_feedback.py --sign "Thank you" --video attempts/thank_you_attempt1.mp4

This file is self-contained when copied together with isl/video_io.py (put
both in the same folder, or copy the whole isl/ package). The preview is
mirrored like a mirror; the saved video is NOT mirrored, so left and right
match the reference videos. Use --flip only if your camera driver already
mirrors the image (check: raise your RIGHT hand; in the saved video it should
appear on the LEFT side of the picture, as when someone films you).

Tips: stand so your head, shoulders and both hands (down by your waist) are
visible; start with hands down, sign once, return hands down; good light.
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

try:
    from isl.video_io import record_webcam
except ImportError:                      # copied next to video_io.py
    from video_io import record_webcam


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--camera", default="0", help="camera index (or a video file, for testing)")
    ap.add_argument("--countdown", type=int, default=3)
    ap.add_argument("--flip", action="store_true")
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--out", default="attempt.mp4")
    args = ap.parse_args()
    path, info = record_webcam(args.out, args.seconds, args.camera, args.countdown, args.flip,
                               show=not args.no_preview)
    print(f"Saved {path}  ({info['output_frames']} frames at 15 fps, size {info['output_size']}, "
          f"camera ~{info['measured_fps'] and round(info['measured_fps'], 1)} fps)")


if __name__ == "__main__":
    main()
