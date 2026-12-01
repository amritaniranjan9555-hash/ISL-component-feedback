"""
Reference bank: the usable reference recordings of ONE sign, kept as
individual sequences (never averaged - signer IDs are unknown, so averaging
could mix signers, and DTW works on individual sequences anyway).

Layout: reference_bank/<sign_id>_<slug>/
    manifest.json        sign info, criteria, primary hand, every candidate
                         video with included/excluded + reasons + quality
    manifest.csv         same, one row per candidate video
    references/<stem>.npz   exact copy of the feature file of each INCLUDED video
    handshape_scaler.json   copy of features/handshape_scaler.json
"""

import json
import re
from pathlib import Path

import numpy as np

from .cleaning import HANDS
from .landmarks_io import PROJECT_DIR, load_npz
from .pipeline import seg_from_arrays
from .segmentation import active_mask

BANK_ROOT = PROJECT_DIR / "reference_bank"
DEFAULT_CRITERIA = {
    "min_pose_valid": 0.9,        # fraction of all frames
    "min_active_coverage": 0.5,   # valid palm frames / frames in the active range
    "min_active_valid_frames": 8,
}


def bank_dir(sign_id, sign_name):
    slug = re.sub(r"[^a-z0-9]+", "_", sign_name.lower()).strip("_")
    return BANK_ROOT / f"{sign_id}_{slug}"


def hand_quality(F, hand, criteria):
    seg = seg_from_arrays(F, hand)
    T = len(F["pose_valid"])
    act = active_mask(seg, T)
    valid = F[f"movement_{hand}_valid"]
    n_act = int(act.sum())
    n_valid = int((valid & act).sum())
    cov = n_valid / n_act if n_act else 0.0
    reasons = []
    if seg["active_range"] is None:
        reasons.append("no active signing detected")
    else:
        if cov < criteria["min_active_coverage"]:
            reasons.append(f"active-range coverage {cov:.2f} < {criteria['min_active_coverage']}")
        fps = float(F["fps"]) if "fps" in F else 15.0          # frame minimum kept as the same duration
        min_frames = int(round(criteria["min_active_valid_frames"] * fps / 15.0))
        if n_valid < min_frames:
            reasons.append(f"only {n_valid} valid frames in active range")
    labels = F[f"segment_labels_{hand}"]
    segments, start = [], 0
    for t in range(1, T + 1):
        if t == T or labels[t] != labels[start]:
            segments.append([str(labels[start]), start, t - 1])
            start = t
    return {
        "usable": not reasons, "reasons": reasons,
        "active_range": list(seg["active_range"]) if seg["active_range"] else None,
        "active_frames": n_act, "active_valid_frames": n_valid,
        "active_coverage": round(cov, 3),
        "detected_frames": int(F[f"{hand}_detected"].sum()),
        "interpolated_frames": int(F[f"{hand}_interpolated"].sum()),
        "rejected_frames": int(F[f"{hand}_rejected"].sum()),
        "orientation_reliable_in_active": round(float((F[f"orientation_{hand}_valid"] & act).sum())
                                                / max(n_act, 1), 3),
        "path_length_sw": None if not np.isfinite(F[f"movement_summary_{hand}"][0])
        else round(float(F[f"movement_summary_{hand}"][0]), 3),
        "n_holds": sum(1 for s in segments if s[0] == "hold"),
        "n_moves": sum(1 for s in segments if s[0] == "move"),
        "segments": segments,
    }


def choose_primary_hand(qualities):
    """Hand that is usable in more candidate videos (tie -> right)."""
    counts = {h: sum(q[h]["usable"] for q in qualities) for h in HANDS}
    primary = "right" if counts["right"] >= counts["left"] else "left"
    secondary = "left" if primary == "right" else "right"
    two_handed = counts[secondary] >= 0.5 * len(qualities)
    return primary, secondary, two_handed, counts


def load_bank(path):
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    scaler = json.loads((path / "handshape_scaler.json").read_text())
    refs = []
    for entry in manifest["videos"]:
        if entry["included"]:
            F = load_npz(path / entry["bank_file"])
            refs.append({"entry": entry, "F": F,
                         "seg": {h: seg_from_arrays(F, h) for h in HANDS}})
    return manifest, np.array(scaler["std"]), refs
