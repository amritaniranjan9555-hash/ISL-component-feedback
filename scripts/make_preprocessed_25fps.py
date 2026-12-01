#!/usr/bin/env python3
"""
25 fps re-run, Stage A step 1 (docs/FPS25_RERUN.md): convert the ORIGINAL
recordings (extracted/*.MOV, 25 fps, 1920x1080) to preprocessed_25fps/*.mp4
with EVERY frame kept (no 15 fps resampling) and the SAME size as the 15 fps
set (fit inside 640x480 keeping the aspect ratio -> 640x360, bicubic). Only the
frame rate changes. Writes inventory_25fps.csv (same rows, new file_path, fps,
frame_count) so the unchanged extraction script can be pointed at it.

ffmpeg is not available on the cluster, so OpenCV is used (mp4v); the 15 fps
set was made with ffmpeg/libx264 - a small codec difference, stated in the doc.

    python scripts/make_preprocessed_25fps.py        (compute node: needs cv2)
"""

import csv
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from isl.video_io import target_size  # noqa: E402

OUT_DIR = "preprocessed_25fps"


def main():
    rows = list(csv.DictReader(open(ROOT / "inventory.csv")))
    out_rows, failed = [], []
    for k, r in enumerate(rows):
        src = ROOT / r["original_path"]
        rel = Path(r["file_path"]).relative_to("preprocessed")
        dst = ROOT / OUT_DIR / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(src))
        fps = cap.get(cv2.CAP_PROP_FPS)
        w0, h0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        size = target_size(w0, h0)
        wr = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        n = 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            wr.write(cv2.resize(f, size, interpolation=cv2.INTER_CUBIC))
            n += 1
        cap.release()
        wr.release()
        if n == 0:
            failed.append(str(src))
            continue
        r2 = dict(r)
        r2.update(file_path=str(Path(OUT_DIR) / rel), fps=f"{fps:.3f}", width=str(size[0]), height=str(size[1]),
                  frame_count=str(n), duration_s=f"{n / fps:.3f}")
        out_rows.append(r2)
        if k % 20 == 0:
            print(f"[{k + 1}/{len(rows)}] {rel}  {fps:.2f} fps  {n} frames  {size}", flush=True)
    with open(ROOT / "inventory_25fps.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"done: {len(out_rows)} videos, {len(failed)} failed {failed}")


if __name__ == "__main__":
    main()
