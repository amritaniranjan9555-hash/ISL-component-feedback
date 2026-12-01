"""
Data for the visual comparison on the result page (UX redesign, 2026-11-27).

Packages what the analysis ALREADY measured, for drawing only:
  * the learner's MediaPipe hand landmarks (the job's landmarks.npz) and the
    reference signer's (the landmark file of the DTW template's source clip),
    per frame, image coordinates in [0, 1]; a frame where MediaPipe found no
    hand is null (never filled in or interpolated);
  * the existing DTW frame map attempt frame -> reference frame
    (analysis["alignment_to_template"], the alignment the tcn_v4 model uses);
  * the signing windows (attempt: DTW tempo span; reference: template active
    range).

No model call, no new scores. Any failure returns None, so the comparison can
never break an analysis.
"""

from pathlib import Path

import numpy as np

from isl.cleaning import DEFAULT_PARAMS as CLEAN_PARAMS
from isl.features_v2 import role_hands
from isl.landmarks_io import PROJECT_DIR


def reference_landmark_path(bundle, sign):
    t = (bundle.manifest.get("templates") or {}).get("sources") or {}
    signs = getattr(bundle, "signs", None) or []
    src = t.get(str(signs.index(sign))) if sign in signs else None
    if not src:
        return None
    p = PROJECT_DIR / src.replace("preprocessed/", "landmarks/", 1)
    p = p.with_suffix(".npz")
    return p if p.exists() else None


def _hand_frames(z, hand):
    pts, present = z[f"{hand}_hand"], z[f"{hand}_present"]
    out = []
    for t in range(len(present)):
        xy = pts[t, :, :2]
        if not present[t] or not np.isfinite(xy).all():
            out.append(None)
        else:
            out.append(np.round(xy, 4).tolist())
    return out


# same short-gap rule as the model's own cleaning step (isl/cleaning.py: gaps <= 5 frames interpolated)
MAX_FILL_GAP = CLEAN_PARAMS["max_gap_frames"]


def fill_short_gaps(frames, max_gap=MAX_FILL_GAP):
    """Display-only estimate for SHORT tracking gaps: a run of at most `max_gap`
    missing frames with a measured frame on both sides is linearly interpolated
    between those two frames. Returns a separate list (estimate at gap frames,
    None everywhere else); the measured `frames` are not changed."""
    est = [None] * len(frames)
    t, n = 0, len(frames)
    while t < n:
        if frames[t] is not None:
            t += 1
            continue
        a = t
        while t < n and frames[t] is None:
            t += 1
        if a > 0 and t < n and t - a <= max_gap:
            p0, p1 = np.asarray(frames[a - 1]), np.asarray(frames[t])
            for k in range(a, t):
                w = (k - a + 1) / (t - a + 1)
                est[k] = np.round((1 - w) * p0 + w * p1, 4).tolist()
    return est


# upper-body MediaPipe pose points drawn in the body view (face outline, shoulders, arms, hips)
POSE_POINTS = [0, 2, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 23, 24]


def _pose_frames(z):
    pose, present = z["pose"], z["pose_present"]
    out = []
    for t in range(len(present)):
        xy = pose[t, POSE_POINTS, :2]
        out.append(np.round(xy, 4).tolist() if present[t] and np.isfinite(xy).all() else None)
    return out


def _body_frame(z):
    """Shoulder-based body coordinates, as in the model's location features
    (isl/features: origin = shoulder midpoint, unit = median shoulder width, px)."""
    w, h = float(z["width"]), float(z["height"])
    P = z["pose"][:, :, :2] * np.array([w, h])
    ok = np.asarray(z["pose_present"], bool) & np.isfinite(P[:, [11, 12]]).all(axis=(1, 2))
    if not ok.any():
        return None
    sw = float(np.median(np.linalg.norm(P[ok, 11] - P[ok, 12], axis=1)))
    return {"shoulder_width_px": round(sw, 2)} if sw > 1e-6 else None


def _side(z, roles):
    hands = {role: _hand_frames(z, hand) for role, hand in roles.items()}
    return {"n_frames": int(len(z["pose_present"])), "fps": float(z["fps"]),
            "width": int(z["width"]), "height": int(z["height"]),
            "hands": hands,
            "hands_estimated": {role: fill_short_gaps(f) for role, f in hands.items()},
            "pose": _pose_frames(z), "pose_points": POSE_POINTS, "body": _body_frame(z)}


def build_comparison(analysis, bundle, attempt_landmarks, mirrored=False):
    try:
        align = analysis.get("alignment_to_template")
        ref_p = reference_landmark_path(bundle, analysis["sign"])
        if not align or ref_p is None or attempt_landmarks is None or not Path(attempt_landmarks).exists():
            return None
        roles = role_hands(bundle.manifest.get("dominant_hand", "right"))
        with np.load(attempt_landmarks, allow_pickle=False) as za, np.load(ref_p, allow_pickle=False) as zr:
            att, ref = _side(za, roles), _side(zr, roles)
        if len(align) != att["n_frames"]:
            return None
        if max(align) > ref["n_frames"] - 1:
            return None
        tpl = (bundle.templates or {}).get(bundle.sign_index(analysis["sign"])) if bundle.templates else None
        ref_win = None if not tpl or tpl.get("active") is None else [int(tpl["active"][0]), int(tpl["active"][1])]
        span = (analysis.get("tempo") or {}).get("attempt_frames")
        return {
            "attempt": {**att, "mirrored": bool(mirrored)},   # landmarks of the analysed (possibly flipped) video
            "reference": ref,
            "alignment": [round(float(a), 2) for a in align],
            "attempt_window": None if not span else [int(span[0]), int(span[1])],
            "reference_window": ref_win,
            "two_handed": bool(analysis.get("two_handed_sign")),
            "note": ("Body and hand points as tracked by MediaPipe in each video. Short gaps of up to "
                     f"{MAX_FILL_GAP} frames where a hand was not found are drawn as an estimate between the "
                     "frames before and after, the same short-gap rule the model's cleaning step uses; longer "
                     "gaps stay empty. The matching reference frame comes from the same DTW alignment the model uses."),
        }
    except Exception:
        return None
