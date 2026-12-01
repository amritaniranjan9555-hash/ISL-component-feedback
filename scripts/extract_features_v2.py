#!/usr/bin/env python3
"""
Features v2 for every video (NumPy only; no MediaPipe needed).

Reads the stored landmarks, runs the unchanged pipeline (cleaning, features v1,
segmentation) and writes the v2 model input alongside, never over, v1:

    features_v2/Greetings/<sign folder>/<video>.npz
        X (T, 93) float32 (NaN = missing), M (T, 9) bool, feature_names, mask_names,
        segment_labels_dominant/nondominant, active_range_dominant/nondominant,
        timestamps_ms, frame_indices, fps, source_path, sign_id, sign_name,
        session, dominant_hand, feature_version
    reports/features_v2_summary.json   (vz signal check, dimensions, counts)

    python scripts/extract_features_v2.py [--overwrite]
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from isl.features_v2 import (FEATURE_NAMES_V2, FEATURE_VERSION, MASK_NAMES_V2,  # noqa: E402
                             check_vz_signal, compute_features_v2)
from isl.landmarks_io import landmark_path, load_landmarks, read_inventory, relative_output_path  # noqa: E402
from isl.pipeline import process  # noqa: E402

from isl.landmarks_io import DATA_VARIANT  # noqa: E402
OUT_ROOT = ROOT / ("features_v2" + (f"_{DATA_VARIANT}" if DATA_VARIANT else ""))
DOMINANT = "right"   # verified: primary hand is right for all 9 signs (docs/PIPELINE.md, section B)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    sessions = {r["file_path"]: r["session_id"]
                for r in csv.DictReader(open(ROOT / "reports" / "recording_sessions.csv"))}
    rows = read_inventory()
    checks, written, skipped = [], 0, 0
    for r in rows:
        raw = load_landmarks(landmark_path(r["file_path"]))
        clean, feats, segs = process(raw)
        F2 = compute_features_v2(raw, clean, feats, DOMINANT)
        roles = F2["roles"]
        checks.append((F2, segs[roles["dominant"]]["labels"]))
        out = relative_output_path(r["file_path"], OUT_ROOT)
        if out.exists() and not args.overwrite:
            skipped += 1
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        arrays = {
            "X": F2["X"], "M": F2["M"],
            "feature_names": np.array(FEATURE_NAMES_V2), "mask_names": np.array(MASK_NAMES_V2),
            "timestamps_ms": clean["timestamps_ms"], "frame_indices": clean["frame_indices"],
            "fps": np.array(clean["fps"]), "source_path": np.array(r["file_path"]),
            "sign_id": np.array(r["sign_id"]), "sign_name": np.array(r["sign_name"]),
            "session": np.array(sessions.get(r["file_path"], "unknown")),
            "dominant_hand": np.array(roles["dominant"]), "feature_version": np.array(FEATURE_VERSION),
        }
        for role, hand in roles.items():
            arrays[f"segment_labels_{role}"] = segs[hand]["labels"]
            ar = segs[hand]["active_range"]
            arrays[f"active_range_{role}"] = np.array(ar if ar else (-1, -1), dtype=np.int32)
        tmp = out.with_name(out.stem + ".partial.npz")
        np.savez_compressed(tmp, **arrays)
        tmp.replace(out)
        written += 1
    vz = check_vz_signal(checks)
    summary = {"videos": len(rows), "written": written, "skipped_existing": skipped,
               "n_features": len(FEATURE_NAMES_V2), "n_masks": len(MASK_NAMES_V2),
               "dominant_hand": DOMINANT, "vz_check": vz,
               "mask_true_fraction": {n: float(np.mean(np.concatenate([c[0]["M"][:, i] for c in checks])))
                                      for i, n in enumerate(MASK_NAMES_V2)}}
    (ROOT / "reports" / ("features_v2_summary" + (f"_{DATA_VARIANT}" if DATA_VARIANT else "") + ".json")).write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
