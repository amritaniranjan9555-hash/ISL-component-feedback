"""
Hold / movement segmentation from palm-centre speed (one hand at a time).

Frame labels:
    "missing" - no valid palm position or speed (never treated as a hold)
    "rest"    - palm low (below rest_y, i.e. hands down by the waist)
    "hold"    - slow (speed < hold_speed) for at least min_hold_frames
    "move"    - everything else
Speed is in shoulder widths per second (see isl.features).

Defaults were chosen by inspecting Thank-you speed curves (15 fps):
rest/holds are typically < 0.5 sw/s, movements peak at 3-7 sw/s.

The "active range" is the span from the first to the last hold/move frame,
extended over adjacent missing frames up to a rest frame (so detection gaps
during signing lower the coverage). DTW comparisons use only this span, so long resting
periods at the start/end (which differ between videos) do not dilute or
artificially lower the distance.
"""

import numpy as np

from .cleaning import runs

DEFAULT_SEG_PARAMS = {
    "hold_speed": 0.6,        # shoulder widths / second
    "min_hold_frames": 2,
    "rest_y": -1.3,           # palm y (shoulder widths, up = +) below which a hand is "rest", whatever its speed
}
LABELS = ("missing", "rest", "hold", "move")


def segment_hand(movement, valid, fps, timestamps_ms=None, params=None):
    """movement: (T, 9) movement features (x, y, ..., speed at col 6)."""
    scaled = {} if abs(float(fps) - 15.0) < 0.01 else {                 # same duration at other frame rates
        "min_hold_frames": max(1, int(round(DEFAULT_SEG_PARAMS["min_hold_frames"] * float(fps) / 15.0)))}
    p = dict(DEFAULT_SEG_PARAMS, **scaled, **(params or {}))
    T = len(valid)
    y = movement[:, 1]
    speed = movement[:, 6]
    known = np.asarray(valid, bool) & np.isfinite(speed)
    with np.errstate(invalid="ignore"):
        slow = known & (speed < p["hold_speed"])

    # Labels are assigned in priority order, later rules overwriting earlier
    # ones: move (default) -> missing -> hold (slow for >= min_hold_frames)
    # -> rest (position below rest_y). Missing frames are never a hold.
    labels = np.full(T, "move", dtype="U7")
    labels[~known] = "missing"
    for s, e in runs(slow):
        if e - s >= p["min_hold_frames"]:
            labels[s:e] = "hold"
    # Rest is defined by POSITION only: a palm below rest_y (hands down at
    # waist level) is not signing, whatever its speed. This also removes the
    # fast transition through the waist zone at the start/end of a video,
    # and avoids boundary artefacts in the speed estimate at frame 0.
    with np.errstate(invalid="ignore"):
        labels[known & (y < p["rest_y"])] = "rest"

    if timestamps_ms is None:
        timestamps_ms = np.round(np.arange(T) * 1000.0 / fps).astype(int)
    segments = []
    start = 0
    for t in range(1, T + 1):
        if t == T or labels[t] != labels[start]:
            segments.append({
                "label": str(labels[start]), "start_frame": int(start), "end_frame": int(t - 1),
                "start_ms": int(timestamps_ms[start]), "end_ms": int(timestamps_ms[t - 1]),
                "n_frames": int(t - start),
            })
            start = t

    # Active range: first..last hold/move frame, extended over neighbouring
    # MISSING frames until a rest frame or the video boundary. Missing frames
    # in the middle of signing therefore count against coverage instead of
    # being silently ignored.
    active = np.where((labels == "hold") | (labels == "move"))[0]
    if len(active):
        a, b = int(active[0]), int(active[-1])
        while a > 0 and labels[a - 1] == "missing":
            a -= 1
        while b < T - 1 and labels[b + 1] == "missing":
            b += 1
        active_range = (a, b)
    else:
        active_range = None
    return {"labels": labels, "segments": segments, "active_range": active_range,
            "params": p}


def active_mask(seg, T):
    """Boolean mask that is True inside the active range."""
    mask = np.zeros(T, dtype=bool)
    if seg["active_range"] is not None:
        a, b = seg["active_range"]
        mask[a:b + 1] = True
    return mask


def summarise(seg):
    labels = seg["labels"]
    counts = {lab: int((labels == lab).sum()) for lab in LABELS}
    return {
        **{f"n_{k}": v for k, v in counts.items()},
        "n_holds": sum(1 for s in seg["segments"] if s["label"] == "hold"),
        "n_moves": sum(1 for s in seg["segments"] if s["label"] == "move"),
        "active_start": seg["active_range"][0] if seg["active_range"] else -1,
        "active_end": seg["active_range"][1] if seg["active_range"] else -1,
    }
