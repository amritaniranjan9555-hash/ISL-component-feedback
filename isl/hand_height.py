"""
Hand-height check (rule-based measurement, not the model), added 2026-11-29.

Why: the learned location head does not react to a hand that is held higher
for the whole sign (signer-shift augmentation taught it that a constant offset
is "another person"). A learner test (Thank you signed with the hands near the
nose) went unnoticed. This check measures it directly.

Measure (per hand, per clip): the hand's highest point while visible =
5th percentile over frames of the middle-finger knuckle height (hand landmark 9),
in the model's body units: origin = shoulder midpoint (per frame), unit = median
shoulder width (px), y down (negative = above the shoulder line). Raw MediaPipe
landmarks, so the same numbers come from the dataset and from an uploaded video.

Rule: flagged "higher" if the learner's peak is above the HIGHEST peak of any
reference recording of that sign by more than `margin` shoulder widths.
margin = 0.10 was chosen by the false-flag rate on correct dataset signing
(leave-one-session-out: each clip against the other sessions only), not on the
learner test: see configs/hand_height_reference.json ("validation").
Only "higher" is checked; lower/sideways positions are not.
"""

import json

import numpy as np

KNUCKLE = 9          # middle-finger MCP
PEAK_PERCENTILE = 5  # robust "highest point"
MIN_FRAMES = 3


def hand_peaks(raw, with_frames=False):
    """{'right': peak or None, 'left': peak or None} in shoulder widths (negative = above shoulders).
    with_frames: also {'right_frame': frame of the hand's highest point, ...}."""
    w, h = float(raw["width"]), float(raw["height"])
    P = np.asarray(raw["pose"])[:, :, :2] * [w, h]
    ok = np.asarray(raw["pose_present"], bool) & np.isfinite(P[:, [11, 12]]).all(axis=(1, 2))
    out = {"right": None, "left": None}
    frames = {"right_frame": None, "left_frame": None}
    if ok.sum() < MIN_FRAMES:
        return {**out, **frames} if with_frames else out
    sw = float(np.median(np.linalg.norm(P[ok, 11] - P[ok, 12], axis=1)))
    if not sw > 1e-6:
        return {**out, **frames} if with_frames else out
    mid_y = (P[:, 11, 1] + P[:, 12, 1]) / 2
    for hand in list(out):
        H = np.asarray(raw[f"{hand}_hand"])[:, KNUCKLE, 1] * h
        pr = ok & np.asarray(raw[f"{hand}_present"], bool) & np.isfinite(H)
        if pr.sum() >= MIN_FRAMES:
            y = (H[pr] - mid_y[pr]) / sw
            out[hand] = float(np.percentile(y, PEAK_PERCENTILE))
            idx = np.flatnonzero(pr)
            frames[f"{hand}_frame"] = int(idx[np.argmin(np.abs(y - out[hand]))])   # frame nearest the peak value
    return {**out, **frames} if with_frames else out


class HeightReferences:
    def __init__(self, path):
        d = json.loads(open(path).read())
        self.margin = float(d["margin"])
        self.signs = d["signs"]            # sign -> hand -> {"highest": float, "n": int}
        self.validation = d.get("validation")

    def highest(self, sign, hand):
        e = (self.signs.get(sign) or {}).get(hand)
        return None if not e else e["highest"]


def check(peaks, sign, roles, refs, used_roles):
    """Per used role: {'hand': role, 'status': 'higher'|'ok'|'not_measured', 'peak', 'reference_highest',
    'margin'}. roles: role -> anatomical hand."""
    out = []
    for role in used_roles:
        hand = roles[role]
        p, top = peaks.get(hand), refs.highest(sign, hand)
        if p is None or top is None:
            status = "not_measured"
        else:
            status = "higher" if p < top - refs.margin else "ok"
        out.append({"hand": role, "status": status, "peak": None if p is None else round(p, 3),
                    "reference_highest": None if top is None else round(top, 3), "margin": refs.margin})
    return out
