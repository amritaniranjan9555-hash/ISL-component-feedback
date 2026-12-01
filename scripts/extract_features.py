#!/usr/bin/env python3
"""
Clean landmarks, compute the 4 feature groups and hold/movement segmentation
for every video in inventory.csv (or one sign). NumPy/SciPy only.

Raw landmark files are only read. Outputs:
    features/Greetings/<sign folder>/<video>.npz   (one per video)
    features/handshape_scaler.json                 per-feature std of handshape
    features/README.md                             file format
    reports/feature_summary.csv                    cleaning + segmentation stats

Existing feature files are skipped unless --overwrite is given.

    python scripts/extract_features.py --all
    python scripts/extract_features.py --sign "Thank you"
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from isl.features import HANDSHAPE_NAMES, NAMES  # noqa: E402
from isl.landmarks_io import (FEATURE_ROOT, PROJECT_DIR, feature_path, landmark_path,  # noqa: E402
                              load_landmarks, load_npz, read_inventory, rows_for_sign)
from isl.pipeline import process, save_features, segment_summary, to_arrays  # noqa: E402

README = """# Feature files

One file per video: `features/<category>/<sign folder>/<video stem>.npz`
(same relative path as the video, so equal filenames in different sign folders
never collide). Created by `scripts/extract_features.py` from
`landmarks/...npz` using `isl.pipeline.process` (cleaning -> features ->
segmentation). Load with `numpy.load(path)` (no pickle needed).

T = number of frames; `<hand>` is `left` or `right` (the SIGNER's anatomical
hand, assigned from the pose wrists). Invalid frames are NaN and have
`*_valid == False`; missing data is never stored as 0.

| key | shape | meaning |
|---|---|---|
| handshape_<hand> | (T, 29) | see `handshape_names`; angles in degrees, distances / palm length |
| handshape_<hand>_valid | (T,) bool | hand valid (detected or short-gap interpolated) |
| location_<hand> | (T, 7) | `location_names`; body coordinates in shoulder widths |
| location_<hand>_valid | (T,) bool | hand and pose valid |
| movement_<hand> | (T, 9) | `movement_names`; x, y, dx, dy, vx, vy (sw/s), speed, dir_x, dir_y |
| movement_<hand>_valid | (T,) bool | palm position valid |
| movement_summary_<hand> | (6,) | `movement_summary_names` |
| orientation_<hand> | (T, 6) | palm normal xyz + finger direction xyz (body axes) |
| orientation_<hand>_valid | (T,) bool | reliable orientation only |
| hand_distance, hand_distance_valid | (T,) | palm-to-palm distance (sw) when both hands valid |
| segment_labels_<hand> | (T,) str | missing / rest / hold / move |
| active_range_<hand> | (2,) int | first, last active frame (-1, -1 if none) |
| <hand>_detected / _rejected / _interpolated / _valid | (T,) bool | cleaning masks |
| pose_valid, frame_indices, timestamps_ms | (T,) | |
| fps, frame_count, body_scale_px | scalar | body_scale_px = shoulder width in pixels |
| source_path, sign_id, sign_name, sign_folder | str | copied from the landmark file |
| feature_version, params_json | | parameters used (cleaning, features, segmentation) |

Body coordinates: origin = shoulder midpoint, unit = shoulder width,
+X = towards the signer's left shoulder, +Y = up. Orientation axes: same X/Y,
+Z = from the body towards the camera. See `isl/cleaning.py`, `isl/features.py`
and `isl/segmentation.py` for details. `handshape_scaler.json` holds the
per-feature standard deviation over all valid frames of all videos, used to
put handshape features on a common scale for DTW.
"""


def main():
    ap = argparse.ArgumentParser(description="Compute features for all videos or one sign.")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--all", action="store_true")
    g.add_argument("--sign")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-scaler", action="store_true", help="do not (re)compute the scaler")
    args = ap.parse_args()

    rows = read_inventory()
    rows = rows if args.all else rows_for_sign(rows, args.sign)
    FEATURE_ROOT.mkdir(exist_ok=True)
    (FEATURE_ROOT / "README.md").write_text(README)

    summary, failed = [], 0
    dims = set()
    for n, row in enumerate(rows, 1):
        src, dst = landmark_path(row["file_path"]), feature_path(row["file_path"])
        rec = {"file_path": row["file_path"], "feature_path": str(dst.relative_to(PROJECT_DIR))}
        try:
            raw = load_landmarks(src)
            clean, feats, segs = process(raw)
            arrays = to_arrays(raw, clean, feats, segs)
            dims.add(tuple(arrays[f"{g}_{h}"].shape[1] for g in
                           ("handshape", "location", "movement", "orientation") for h in ("left", "right")))
            if dst.exists() and not args.overwrite:
                rec["status"] = "skipped_exists"
            else:
                save_features(dst, arrays, overwrite=args.overwrite)
                rec["status"] = "ok"
            T = clean["T"]
            rec["frames"] = T
            ss = segment_summary(segs)
            for h in ("left", "right"):
                rec[f"{h}_detected"] = int(clean[f"{h}_detected"].sum())
                rec[f"{h}_rejected"] = int(clean[f"{h}_rejected"].sum())
                rec[f"{h}_interpolated"] = int(clean[f"{h}_interpolated"].sum())
                rec[f"{h}_valid_frac"] = round(float(clean[f"{h}_valid"].mean()), 3)
                rec[f"{h}_orient_reliable_frac"] = round(float(feats[f"orientation_{h}_valid"].mean()), 3)
                rec[f"{h}_path_length"] = round(float(feats[f"movement_summary_{h}"][0]), 3) \
                    if np.isfinite(feats[f"movement_summary_{h}"][0]) else ""
                for k in ("n_hold", "n_move", "n_rest", "n_missing", "n_holds", "n_moves",
                          "active_start", "active_end"):
                    rec[f"{h}_{k}"] = ss[h][k]
            rec["body_scale_px"] = round(float(clean["body_scale_px"]), 1)
        except Exception as exc:
            failed += 1
            rec["status"] = f"failed: {type(exc).__name__}: {exc}"
        summary.append(rec)
        print(f"[{n}/{len(rows)}] {rec['status']:<15} {row['file_path']}")

    report = PROJECT_DIR / "reports" / ("feature_summary.csv" if args.all else
                                        f"feature_summary_{rows[0]['sign_id']}.csv")
    report.parent.mkdir(exist_ok=True)
    cols = list(dict.fromkeys(k for r in summary for k in r))
    with open(report, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(summary)

    if args.all and not args.no_scaler:
        stacks = []
        for row in rows:
            F = load_npz(feature_path(row["file_path"]))
            for h in ("left", "right"):
                stacks.append(F[f"handshape_{h}"][F[f"handshape_{h}_valid"]])
        allhs = np.concatenate(stacks)
        std = allhs.std(axis=0)
        scaler = {"names": HANDSHAPE_NAMES, "std": std.tolist(), "mean": allhs.mean(axis=0).tolist(),
                  "n_frames": int(len(allhs)), "n_videos": len(rows),
                  "note": "per-feature std over all valid frames of both hands of all videos"}
        (FEATURE_ROOT / "handshape_scaler.json").write_text(json.dumps(scaler, indent=1))
        print(f"Scaler from {len(allhs)} frames written to features/handshape_scaler.json")

    print(f"\nFeature dimension sets seen (hs/loc/mov/ori x L/R): {dims}")
    print(f"Done. failed={failed}. Summary: {report.relative_to(PROJECT_DIR)}")
    _ = NAMES
    sys.exit(1 if failed or len(dims) != 1 else 0)


if __name__ == "__main__":
    main()
