#!/usr/bin/env python3
"""
Diagnostic figures for cleaning and segmentation (NumPy + Matplotlib only).

    python scripts/plot_examples.py

Writes reports/figures/:
    cleaning_<sign>_<video>_<hand>.png   raw vs cleaned palm centre (videos chosen
                                         automatically: most rejected / interpolated)
    segmentation_<sign>.png              speed + hold/move/rest labels, 4 videos of each of
                                         three signs (Thank you, Hello, How are you)
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from isl.landmarks_io import (PROJECT_DIR, feature_path, landmark_path, load_landmarks,  # noqa: E402
                              load_npz, read_inventory, rows_for_sign)
from isl.pipeline import process  # noqa: E402
from isl.plots import cleaning_figure, segmentation_figure  # noqa: E402

OUT = PROJECT_DIR / "reports" / "figures"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = read_inventory()
    scored = []
    for r in rows:
        F = load_npz(feature_path(r["file_path"]))
        for h in ("left", "right"):
            scored.append((int(F[f"{h}_rejected"].sum()), int(F[f"{h}_interpolated"].sum()), r, h))
    picks = [max(scored, key=lambda x: (x[0], x[1])), max(scored, key=lambda x: (x[1], x[0]))]
    # documented case: pose wrist lost while the hand detection is correct
    for s in scored:
        if s[2]["file_path"] == "preprocessed/Greetings/51. Good Morning/MVI_0098.mp4" and s[3] == "right":
            picks.append(s)
    picks = list({(p[2]["file_path"], p[3]): p for p in picks}.values())
    for _, _, r, h in picks:
        raw = load_landmarks(landmark_path(r["file_path"]))
        clean, _, _ = process(raw)
        px = raw[f"{h}_hand"][:, :, :2].astype(float) * [raw["width"], raw["height"]]
        name = f"{r['sign_id']}_{Path(r['file_path']).stem}"
        p = OUT / f"cleaning_{name}_{h}.png"
        cleaning_figure(px[:, [0, 5, 9, 13, 17]].mean(1), clean, h, f"{r['sign_folder']}/{Path(r['file_path']).stem}", p)
        print("wrote", p.relative_to(PROJECT_DIR), f"(rejected {int(clean[f'{h}_rejected'].sum())}, "
              f"interpolated {int(clean[f'{h}_interpolated'].sum())})")

    for sign in ("Thank you", "Hello", "How are you"):
        rs = rows_for_sign(rows, sign)
        idx = np.linspace(0, len(rs) - 1, 4).astype(int)
        items = [(f"{rs[i]['sign_name']}/{Path(rs[i]['file_path']).stem}",
                  load_npz(feature_path(rs[i]["file_path"]))) for i in idx]
        p = OUT / f"segmentation_{rs[0]['sign_id']}_{sign.replace(' ', '_').lower()}.png"
        segmentation_figure(items, "right", p)
        print("wrote", p.relative_to(PROJECT_DIR))


if __name__ == "__main__":
    main()
