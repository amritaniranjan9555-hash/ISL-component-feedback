"""
Interpretable per-recording descriptors used to explain WHY a component
differs (direction hints for feedback). Computed from the same feature arrays
as DTW, inside the hand's active range only.

Location   hold_x, hold_y         median palm position during holds (or the
                                  whole active range if there are < 2 hold
                                  frames); body coordinates, shoulder widths
           hold_dist_<point>      median distance to forehead_est, nose,
                                  mouth, chin_est, chest_est during holds
Movement   path_length            palm path length in the active range (sw)
           extent_x, extent_y     range of palm x / y in the active range (sw)
           active_duration_s      length of the active range (s)
Handshape  flex_<finger>          mean summed flexion of the finger's 3 joints (deg)
           finger_spread          mean summed spread index-middle-ring-pinky (deg)
           thumb_index_gap        mean thumb-tip to index-tip distance / palm length
Orientation normal_mean, finger_mean   mean unit vectors over reliable frames
"""

import numpy as np

from .features import HANDSHAPE_NAMES, LOCATION_NAMES
from .pipeline import seg_from_arrays
from .segmentation import active_mask

FACE_POINTS = ["forehead_est", "nose", "mouth", "chin_est", "chest_est"]
FINGERS = ["thumb", "index", "middle", "ring", "pinky"]
_HS = {n: i for i, n in enumerate(HANDSHAPE_NAMES)}
_LOC = {n: i for i, n in enumerate(LOCATION_NAMES)}


def _unit_mean(V):
    if len(V) == 0:
        return None
    m = V.mean(axis=0)
    n = np.linalg.norm(m)
    return (m / n).tolist() if n > 1e-9 else None


def hand_descriptors(F, hand):
    seg = seg_from_arrays(F, hand)
    T = len(F["pose_valid"])
    act = active_mask(seg, T)
    d = {"has_active_range": seg["active_range"] is not None}
    if not act.any():
        return d
    fps = float(F["fps"])

    loc = F[f"location_{hand}"]
    lv = F[f"location_{hand}_valid"] & act
    hold = lv & (F[f"segment_labels_{hand}"] == "hold")
    sel = hold if hold.sum() >= 2 else lv
    d["location_from_holds"] = bool(hold.sum() >= 2)
    if sel.any():
        d["hold_x"] = float(np.median(loc[sel, 0]))
        d["hold_y"] = float(np.median(loc[sel, 1]))
        for p in FACE_POINTS:
            d[f"hold_dist_{p}"] = float(np.median(loc[sel, _LOC[f"dist_{p}"]]))

    mv = F[f"movement_{hand}"]
    mvv = F[f"movement_{hand}_valid"] & act
    if mvv.sum() >= 2:
        pos = mv[mvv, :2]
        d["extent_x"] = float(np.ptp(pos[:, 0]))
        d["extent_y"] = float(np.ptp(pos[:, 1]))
        steps = np.linalg.norm(mv[:, 2:4], axis=1)
        ok = mvv & np.isfinite(steps)
        d["path_length"] = float(steps[ok].sum())
    a, b = seg["active_range"]
    d["active_duration_s"] = (b - a + 1) / fps

    hs = F[f"handshape_{hand}"][F[f"handshape_{hand}_valid"] & act]
    if len(hs):
        for f in FINGERS:
            cols = [i for n, i in _HS.items() if n.startswith(f + "_") and n.endswith("_flex_deg")]
            d[f"flex_{f}"] = float(hs[:, cols].sum(axis=1).mean())
        d["finger_spread"] = float(hs[:, [_HS["index_middle_spread_deg"], _HS["middle_ring_spread_deg"],
                                          _HS["ring_pinky_spread_deg"]]].sum(axis=1).mean())
        d["thumb_index_gap"] = float(hs[:, _HS["thumb_tip_to_index_tip"]].mean())

    ori = F[f"orientation_{hand}"][F[f"orientation_{hand}_valid"] & act]
    d["normal_mean"] = _unit_mean(ori[:, :3]) if len(ori) else None
    d["finger_mean"] = _unit_mean(ori[:, 3:]) if len(ori) else None
    return d


def angle_deg(u, v):
    if u is None or v is None:
        return None
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v), -1.0, 1.0))))


def describe_direction(v, hand):
    """Plain-language description of a unit vector in body axes
    (+X towards the signer's left, +Y up, +Z from the body towards the camera)."""
    if v is None:
        return None
    x, y, z = v
    parts = []
    for comp, pos, neg in ((z, "away from you (forwards)", "towards you"),
                           (y, "upwards", "downwards"),
                           (x, "to your left", "to your right")):
        if abs(comp) >= 0.45:
            parts.append((abs(comp), pos if comp > 0 else neg))
    parts.sort(reverse=True)
    if not parts:
        return "in a mixed direction"
    return " and ".join(p for _, p in parts[:2])
