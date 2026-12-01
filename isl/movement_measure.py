"""
Movement effect measure v2 (M5 step 0).

Why: the v1 measure (isl.dl2_data.core_movement_distance: DTW of the centred
core trajectory divided by the median CROSS-SESSION DTW) called 161/172
"amplitude x0.2" samples ambiguous and scored ~5% of correct time-warped clips
above 2. It is kept unchanged for the v1 baseline; this module is used for the
v2 labels only.

Measure: four interpretable descriptors of the dominant hand's MAIN movement
(isl.synthetic.movement_segment, the same segment the perturbations act on),
from the stored v2 features (palm x, y in shoulder widths; 2-D speed):

    extent       range of palm positions along their first principal axis (sw)
    direction    angle of the net displacement first -> last frame (degrees);
                 only defined if the net displacement >= MIN_NET_SW
    path_length  sum of frame-to-frame palm steps (sw)
    duration     segment length in seconds

Natural spread per sign = robust spread over the fold's TRAINING clips:
    extent, path_length, duration: MAD of log(value)   (ratios, scale-free)
    direction: median absolute angular deviation from the circular mean
Effect of an attempt vs its source = max over descriptors of |difference| /
spread (log difference for the ratio descriptors). Pre-declared acceptance
(docs/TCN_DESIGN.md section 5): >= 95% of correct time-warped samples < 2,
and >= 80% of amplitude x0.2 / x2.2 samples >= 2.
"""

import math

import numpy as np

from .features_v2 import FEATURE_NAMES_V2
from .synthetic import movement_segment

DESCRIPTORS = ("extent", "direction", "path_length", "duration")
MIN_NET_SW = 0.10            # below this the net direction is undefined
LOG_SPREAD_FLOOR = 0.05      # a 5% ratio change is the smallest spread allowed
DIR_SPREAD_FLOOR = 5.0       # degrees
_COL = {n: FEATURE_NAMES_V2.index(f"dominant.{n}") for n in ("location.palm_x", "location.palm_y",
                                                                "movement.speed")}


def active_range_from_labels(labels):
    """Same rule as isl.segmentation.segment_hand (first..last hold/move,
    extended over neighbouring missing frames)."""
    labels = np.asarray(labels)
    act = np.flatnonzero((labels == "hold") | (labels == "move"))
    if not len(act):
        return None
    a, b = int(act[0]), int(act[-1])
    while a > 0 and labels[a - 1] == "missing":
        a -= 1
    while b < len(labels) - 1 and labels[b + 1] == "missing":
        b += 1
    return a, b


def movement_descriptors(X, labels, fps=15.0):
    """Descriptors of the main movement of the dominant hand, or None if the
    segment has fewer than 3 valid frames. X: (T, 93) v2 features."""
    ar = active_range_from_labels(labels)
    if ar is None:
        return None
    P = X[:, [_COL["location.palm_x"], _COL["location.palm_y"]]].astype(np.float64)
    speed = X[:, _COL["movement.speed"]].astype(np.float64)
    s, e, _ = movement_segment(labels, ar, speed)
    seg = P[s:e + 1]
    ok = np.isfinite(seg).all(axis=1)
    if ok.sum() < 3:
        return None
    Q = seg[ok]
    centred = Q - Q.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    proj = centred @ vt[0]
    steps = np.diff(seg, axis=0)
    step_ok = np.isfinite(steps).all(axis=1)
    net = Q[-1] - Q[0]
    out = {"extent": float(proj.max() - proj.min()),
           "path_length": float(np.linalg.norm(steps[step_ok], axis=1).sum()),
           "duration": float((e - s + 1) / fps),
           "net": float(np.linalg.norm(net)),
           "direction": (float(math.degrees(math.atan2(net[1], net[0])))
                         if np.linalg.norm(net) >= MIN_NET_SW else None),
           "segment": (int(s), int(e))}
    return out


def _angdiff(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _log(v):
    return math.log(max(v, 1e-3))


def movement_spread(descs):
    """Natural spread from the descriptors of one sign's TRAINING clips."""
    descs = [d for d in descs if d is not None]
    out = {"n_clips": len(descs)}
    for k in ("extent", "path_length", "duration"):
        v = np.array([_log(d[k]) for d in descs])
        out[k] = max(float(np.median(np.abs(v - np.median(v)))), LOG_SPREAD_FLOOR) if len(v) >= 3 else None
    angs = [d["direction"] for d in descs if d["direction"] is not None]
    if len(angs) >= 3:
        r = np.radians(angs)
        mean = math.degrees(math.atan2(np.sin(r).mean(), np.cos(r).mean()))
        out["direction"] = max(float(np.median([_angdiff(a, mean) for a in angs])), DIR_SPREAD_FLOOR)
    else:
        out["direction"] = None
    return out


def movement_effect(src, att, spread):
    """(max effect ratio, {descriptor: ratio}) of attempt vs source; (None, {})
    if not measurable. A descriptor without a spread or undefined in either
    clip is skipped."""
    if src is None or att is None:
        return None, {}
    parts = {}
    for k in ("extent", "path_length", "duration"):
        if spread.get(k):
            parts[k] = abs(_log(att[k]) - _log(src[k])) / spread[k]
    if spread.get("direction") and src["direction"] is not None and att["direction"] is not None:
        parts["direction"] = _angdiff(att["direction"], src["direction"]) / spread["direction"]
    if not parts:
        return None, {}
    return float(max(parts.values())), parts
