"""
Features v2: the model input (v1 stays unchanged for the DTW baseline).

Built ON TOP of the existing pipeline: isl.pipeline.process gives the cleaned
sequence, the v1 features and the segmentation; v2 only re-packages them.

Per hand, per frame (hands ordered by ROLE: dominant, non-dominant):
    handshape   29   = v1 handshape (3-D joint angles / ratios; unchanged)
    location     7   = v1 location (palm x, y + distances to face/chest; unchanged)
    movement     4   = vx, vy, vz, speed            <- CHANGED (v1 had 9)
    orientation  6   = v1 orientation (palm normal + finger direction; unchanged)
plus hand_distance (1) -> 2 x 46 + 1 = 93 values, and 9 validity masks
(<role>.<component> x 8 + hand_distance).

Why movement changed (measured on all 190 videos, docs/PIPELINE.md section A):
  * v1 movement x, y were identical to location palm_x, palm_y in 380/380 hand
    sequences -> location errors would be counted twice;
  * dx, dy correlate 0.95 with vx, vy at a fixed 15 fps -> redundant;
  * dir_x, dir_y are NaN on 50% of valid frames (slow hand) -> poor network input
    and recoverable from vx, vy;
  * vz (new) = wrist DEPTH velocity from the pose world landmarks, towards the
    camera positive, in shoulder widths / s. Depth is noisy (single camera),
    so it is kept only if it passes check_vz_signal() (scripts/extract_features_v2.py).
  * speed = 2-D speed (same as v1, and what segmentation uses).

Invariant (tested): a mask is False exactly where that group has any NaN.
Missing data are NaN, never 0; a model loader must zero-fill AND use the masks.
"""

import numpy as np

from .cleaning import L_SHOULDER, OWN_WRIST, R_SHOULDER, interpolate_short_gaps, smooth_valid_runs
from .features import HANDSHAPE_NAMES, LOCATION_NAMES, ORIENTATION_NAMES, _velocity

FEATURE_VERSION = 2
COMPONENTS = ("handshape", "location", "movement", "orientation")   # canonical order
ROLES = ("dominant", "nondominant")
MOVEMENT_NAMES_V2 = ["vx", "vy", "vz", "speed"]
GROUP_NAMES = {"handshape": HANDSHAPE_NAMES, "location": LOCATION_NAMES,
               "movement": MOVEMENT_NAMES_V2, "orientation": ORIENTATION_NAMES}
GROUP_DIMS = {c: len(n) for c, n in GROUP_NAMES.items()}             # 29, 7, 4, 6
FEATURE_NAMES_V2 = ([f"{r}.{c}.{n}" for r in ROLES for c in COMPONENTS for n in GROUP_NAMES[c]]
                    + ["hand_distance"])
MASK_NAMES_V2 = [f"{r}.{c}" for r in ROLES for c in COMPONENTS] + ["hand_distance"]
N_FEATURES = len(FEATURE_NAMES_V2)      # 93
N_MASKS = len(MASK_NAMES_V2)            # 9


def group_slices():
    """[(mask column, slice of feature columns)] in FEATURE_NAMES_V2 order."""
    out, start = [], 0
    for g, name in enumerate(MASK_NAMES_V2):
        size = 1 if name == "hand_distance" else GROUP_DIMS[name.split(".")[1]]
        out.append((g, slice(start, start + size)))
        start += size
    assert start == N_FEATURES
    return out


def role_hands(dominant):
    """Map roles to anatomical hands, e.g. dominant='right' -> {'dominant': 'right', ...}."""
    if dominant not in ("left", "right"):
        raise ValueError(dominant)
    return {"dominant": dominant, "nondominant": "left" if dominant == "right" else "right"}


def wrist_depth(raw, clean, hand):
    """Depth of the wrist relative to the shoulder midpoint, in (world) shoulder
    widths, TOWARDS the camera positive. Cleaned with the same gap filling and
    smoothing rules as the image landmarks (isl.cleaning DEFAULT_PARAMS).

    Uses the pose WORLD landmarks (metres, MediaPipe's own 3-D estimate), so it
    is independent of image size. If the clean dict was mirrored
    (cleaning.mirror_clean), the wrist index follows the swapped hand."""
    p = clean["params"]
    # after mirroring, the "right" slot holds the original LEFT hand (and vice versa)
    source_hand = ("left" if hand == "right" else "right") if clean.get("mirrored") else hand
    wrist = OWN_WRIST[source_hand]
    pw = np.asarray(raw["pose_world"], dtype=np.float64)
    ok = np.asarray(raw["pose_present"], bool) & np.isfinite(pw[:, [wrist, L_SHOULDER, R_SHOULDER]]).all(axis=(1, 2))
    shoulder_mid_z = (pw[:, L_SHOULDER, 2] + pw[:, R_SHOULDER, 2]) / 2
    width = np.linalg.norm(pw[:, L_SHOULDER] - pw[:, R_SHOULDER], axis=1)
    if not ok.any():
        return np.full(len(pw), np.nan)
    unit = float(np.median(width[ok]))
    depth = -(pw[:, wrist, 2] - shoulder_mid_z) / unit          # MediaPipe z: smaller = closer
    depth[~ok] = np.nan
    depth, interp = interpolate_short_gaps(depth[:, None], ok, p["max_gap_frames"])
    valid = ok | interp
    depth = smooth_valid_runs(depth, valid, p["smooth_window"], p["smooth_polyorder"])[:, 0]
    return depth


def movement_v2(raw, clean, feats_v1, hand):
    """(T, 4) vx, vy, vz, speed and its (T,) mask. vx, vy and speed come from
    the v1 palm-centre velocity (shoulder widths / s); vz from wrist depth."""
    mv1 = feats_v1[f"movement_{hand}"]
    vx, vy, speed = mv1[:, 4], mv1[:, 5], mv1[:, 6]
    # a synthetic sample carries its own (perturbed / re-timed) depth series
    depth = clean[f"{hand}_depth"] if f"{hand}_depth" in clean else wrist_depth(raw, clean, hand)
    valid_hand = feats_v1[f"movement_{hand}_valid"] & np.isfinite(depth)
    depth_masked = np.where(valid_hand, depth, np.nan)
    vz = _velocity(depth_masked[:, None], valid_hand, clean["fps"])[:, 0]
    out = np.column_stack([vx, vy, vz, speed]).astype(np.float64)
    mask = np.isfinite(out).all(axis=1)
    out[~mask] = np.nan
    return out, mask


def compute_features_v2(raw, clean, feats_v1, dominant="right"):
    """Dict of per-role groups and masks, plus the flat (T, 93) matrix and (T, 9) masks."""
    roles = role_hands(dominant)
    T = clean["T"]
    groups, masks = {}, {}
    for role, hand in roles.items():
        for c in COMPONENTS:
            if c == "movement":
                X, m = movement_v2(raw, clean, feats_v1, hand)
            else:
                X = np.array(feats_v1[f"{c}_{hand}"], dtype=np.float64)
                m = np.asarray(feats_v1[f"{c}_{hand}_valid"], bool) & np.isfinite(X).all(axis=1)
                X[~m] = np.nan
            groups[f"{role}.{c}"] = X
            masks[f"{role}.{c}"] = m
    hd = np.asarray(feats_v1["hand_distance"], dtype=np.float64)
    hd_ok = np.asarray(feats_v1["hand_distance_valid"], bool) & np.isfinite(hd)
    hd = np.where(hd_ok, hd, np.nan)
    X = np.concatenate([groups[f"{r}.{c}"] for r in ROLES for c in COMPONENTS] + [hd[:, None]], axis=1)
    M = np.stack([masks[f"{r}.{c}"] for r in ROLES for c in COMPONENTS] + [hd_ok], axis=1)
    assert X.shape == (T, N_FEATURES) and M.shape == (T, N_MASKS)
    return {"X": X.astype(np.float32), "M": M, "roles": roles, "groups": groups, "masks": masks}


def check_vz_signal(items):
    """Is vz above its own noise? For each clip: median |vz| during MOVE frames
    vs during HOLD frames of the dominant hand (hands still -> ideally 0).
    Same ratio for the 2-D speed as a reference. Pre-declared rule: keep vz if
    the median ratio over clips is >= 2 (signal at least twice the noise).
    items: list of (F2_dict, segment_labels_dominant)."""
    rz, rxy = [], []
    for F2, labels in items:
        mv = F2["groups"]["dominant.movement"]
        ok = F2["masks"]["dominant.movement"]
        move = ok & (labels == "move")
        hold = ok & (labels == "hold")
        if move.sum() < 3 or hold.sum() < 2:
            continue
        rz.append(np.median(np.abs(mv[move, 2])) / max(np.median(np.abs(mv[hold, 2])), 1e-6))
        rxy.append(np.median(mv[move, 3]) / max(np.median(mv[hold, 3]), 1e-6))
    return {"n_clips": len(rz), "median_ratio_vz": float(np.median(rz)) if rz else None,
            "median_ratio_speed2d": float(np.median(rxy)) if rxy else None,
            "keep_vz": bool(rz) and float(np.median(rz)) >= 2.0}
