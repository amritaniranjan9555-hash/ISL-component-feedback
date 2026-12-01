"""
Synthetic component errors for DL-2 data preparation.

Errors are applied to a CLEANED landmark sequence (isl.cleaning output), and
features + segmentation are then recomputed with the existing, unchanged
functions (isl.features.compute_features, isl.segmentation.segment_hand).
So every synthetic attempt has exactly the same representation, masks and
missing-data handling as a real attempt. NaN (missing) frames stay NaN; masks
are never altered except by explicit frame re-mapping (repetition, time warp),
which carries masks along with the data.

Only the TARGET hand is modified (default: the sign's primary hand).

Component        what is changed                          landmarks touched
---------------  ---------------------------------------  ------------------------------
handshape        finger joints bent / straightened /      hand WORLD landmarks downstream
                 spread, thumb tucked (3D rotations of    of the rotated joint; wrist and
                 finger bones about anatomical axes)      the 4 finger MCPs never move
orientation      whole hand rotated about the forearm     hand WORLD landmarks (all)
                 axis or the wrist flexion axis
location         hand translated relative to the body     hand BODY-coordinate landmarks
                 (down / up / outward / inward)           (all 21 points, same offset)
movement         path after the first hold changed:       hand BODY-coordinate landmarks;
                 amplitude, direction, truncation,        repetition re-maps frames
                 repetition (back-and-forth)

Why components stay separate:
* handshape features are invariant to hand rotation/translation -> orientation
  and location errors do not change them (tested);
* orientation uses wrist, index-MCP, pinky-MCP and middle-MCP, which handshape
  errors never move -> handshape errors do not change orientation;
* location uses the palm centre (wrist + MCPs) in body coordinates, which is
  not touched by handshape/orientation errors (world landmarks only).
* Movement errors necessarily move the hand after the first hold, so the
  path-based LOCATION distance also changes. Labels follow the phonological
  definition (location = place of articulation at the first hold, which is
  preserved). The measured side effect is recorded per example
  (effect ratios), never hidden.

Documented simplifications: image-space finger landmarks are not updated by
handshape/orientation errors (no feature uses them); rotations do not move the
palm centre in the image.

Transitions: errors are introduced gradually during the rise from rest and
removed during the return to rest (weights ramp 0 -> 1 -> 0), so there are
no jumps that a real learner could not produce.
"""

import copy
import math

import numpy as np

from .cleaning import HANDS
from .features import compute_features
from .pipeline import to_arrays
from .segmentation import segment_hand

COMPONENTS = ("handshape", "location", "movement", "orientation")
FINGER_CHAINS = {"thumb": [1, 2, 3, 4], "index": [5, 6, 7, 8], "middle": [9, 10, 11, 12],
                 "ring": [13, 14, 15, 16], "pinky": [17, 18, 19, 20]}
PALM = [0, 5, 9, 13, 17]


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------

def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return v / n


def rotate(points, pivot, axis, angle_rad):
    """Rodrigues rotation of points (K,3) about `axis` through `pivot`."""
    a = axis / np.linalg.norm(axis)
    v = points - pivot
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return pivot + v * c + np.cross(a, v) * s + np.outer(v @ a, a) * (1 - c)


def palm_normal(P, hand):
    """Palm-facing normal (same convention as isl.features.orientation_features)."""
    a, b = P[5] - P[0], P[17] - P[0]
    n = np.cross(a, b) if hand == "right" else np.cross(b, a)
    return n / np.linalg.norm(n)


def copy_clean(clean):
    return {k: (v.copy() if isinstance(v, np.ndarray) else copy.deepcopy(v)) for k, v in clean.items()}


def recompute(raw, clean):
    """Features, segmentation and npz-style arrays for a (modified) clean dict."""
    feats = compute_features(clean)
    segs = {h: segment_hand(feats[f"movement_{h}"], feats[f"movement_{h}_valid"], clean["fps"],
                            clean["timestamps_ms"]) for h in HANDS}
    return feats, segs, to_arrays(raw, clean, feats, segs)


def phase_weights(labels, active_range, T):
    """0 outside the active range; ramps 0->1 from active start to the first
    hold, 1 through the last hold, 1->0 to the active end. Without holds the
    ramps cover the first / last quarter of the active range."""
    w = np.zeros(T)
    if active_range is None:
        return w
    a, b = active_range
    holds = [t for t in range(a, b + 1) if labels[t] == "hold"]
    if holds:
        h0, h1 = holds[0], holds[-1]
    else:
        q = max(1, (b - a + 1) // 4)
        h0, h1 = min(a + q, b), max(b - q, a)
    for t in range(a, b + 1):
        if t < h0:
            w[t] = (t - a + 1) / (h0 - a + 1)
        elif t <= h1:
            w[t] = 1.0
        else:
            w[t] = (b - t + 1) / (b - h1 + 1)
    return w


def movement_segment(labels, active_range, speed=None):
    """(s, e, b): the main (lexical) movement runs from s to e; b = active end.
      >= 2 hold runs: s = end of the first hold, e = start of the last hold.
      1 hold run:     s = end of that hold, e = halfway between s and b
                      (the second half is the return to rest).
      no holds:       s = FIRST local speed minimum below the active-range
                      median speed, within the middle 60% of the active range
                      (a quasi-hold; needs `speed`; falls back to the slowest
                      frame there), e = halfway to b.
    These rules keep the rise from rest and the return to rest out of the
    transformed segment (checked visually in the diagnostic figures)."""
    a, b = active_range
    runs, t = [], a
    while t <= b:
        if labels[t] == "hold":
            u = t
            while u + 1 <= b and labels[u + 1] == "hold":
                u += 1
            runs.append((t, u))
            t = u + 1
        else:
            t += 1
    if len(runs) >= 2:
        return runs[0][1], runs[-1][0], b
    if len(runs) == 1:
        s = runs[0][1]
        return s, s + (b - s + 1) // 2, b
    s = a
    if speed is not None:
        # quasi-hold = FIRST local speed minimum (below the active-range median)
        # in the middle 60% of the active range: the place of articulation,
        # not the stop after the lexical movement.
        lo, hi = a + int(0.2 * (b - a)), b - int(0.2 * (b - a))
        sp = np.asarray(speed, float)
        finite = [t for t in range(a, b + 1) if np.isfinite(sp[t])]
        med = np.median(sp[finite]) if finite else np.inf
        cand = [t for t in range(max(lo, a + 1), min(hi, b - 1) + 1)
                if np.isfinite(sp[t]) and sp[t] <= med
                and sp[t] <= np.nan_to_num(sp[t - 1], nan=np.inf)
                and sp[t] <= np.nan_to_num(sp[t + 1], nan=np.inf)]
        if cand:
            s = cand[0]
        else:
            mid = [t for t in range(lo, hi + 1) if np.isfinite(sp[t])]
            if mid:
                s = min(mid, key=lambda t: sp[t])
    return s, s + (b - s + 1) // 2, b


def palm_speed(clean, hand):
    P = clean[f"{hand}_body"][:, PALM].mean(axis=1)
    return np.linalg.norm(np.gradient(P, axis=0), axis=1)


def core_range(labels, active_range, speed=None):
    """Lexical core of the sign, consistent with movement_segment():
      >= 2 hold runs: start of the first hold .. end of the last hold
      1 hold run:     start of the hold .. e of movement_segment
      no holds:       s .. e of movement_segment (quasi-hold onwards)
    Excludes most of the rise from rest and the return to rest, which every
    sign shares."""
    if active_range is None:
        return None
    a, b = active_range
    holds = [t for t in range(a, b + 1) if labels[t] == "hold"]
    s, e, _ = movement_segment(labels, active_range, speed)
    if not holds:
        return s, e
    runs_end = [t for t in holds if t + 1 > b or labels[t + 1] != "hold"]
    if len(runs_end) >= 2:
        return holds[0], holds[-1]
    return holds[0], e


def palm_centre(clean, hand):
    return clean[f"{hand}_body"][:, PALM].mean(axis=1)


# ----------------------------------------------------------------------------
# component transforms (modify `clean` in place, return per-frame weight mask)
# ----------------------------------------------------------------------------

def _bend_joint(P, joint, child, downstream, n, angle, axis=None):
    """Flex (angle > 0) the bone joint->child and everything downstream about
    `axis` through the joint. For the four fingers the axis is the hand's
    lateral axis (index MCP - pinky MCP), signed ONCE per hand (flexion_axis)
    so that positive angles move the palm direction towards the palm side:
    all finger joints are parallel hinges and flex in the same sense.
    (Rotating each bone 'towards n', or choosing the sign per bone, straightens
    already-bent fingers - found by test_curl_increases_flexion.)"""
    b = P[child] - P[joint]
    if axis is None:
        axis = np.cross(b, n)
    if np.linalg.norm(axis) < 1e-9 or abs(angle) < 1e-9:
        return P
    P[downstream] = rotate(P[downstream], P[joint], axis, angle)
    return P


def flexion_axis(P, n):
    """Hand lateral axis (index MCP - pinky MCP) signed so that rotating the
    palm direction (wrist -> middle MCP) about it moves it towards n."""
    lat = P[5] - P[17]
    palm_dir = P[9] - P[0]
    return lat if np.dot(np.cross(lat, palm_dir), n) > 0 else -lat


def _bend_angle(P, parent, joint, child):
    u, v = P[joint] - P[parent], P[child] - P[joint]
    c = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
    return math.acos(max(-1.0, min(1.0, c)))


def handshape_curl(clean, hand, w, fingers=("index", "middle", "ring", "pinky"), degrees=50.0,
                   joints=("mcp", "pip", "dip")):
    """Bend (degrees > 0) or straighten (degrees < 0, never past straight) the
    chosen fingers at the chosen joints, towards / away from the palm."""
    W = clean[f"{hand}_world_body"]
    for t in np.where(w > 0)[0]:
        P = W[t]
        if not np.isfinite(P).all():
            continue
        n = palm_normal(P, hand)
        lateral = flexion_axis(P, n)
        for f in fingers:
            c = FINGER_CHAINS[f]
            names = ("cmc", "mcp", "ip") if f == "thumb" else ("mcp", "pip", "dip")
            for k, jn in enumerate(names):
                if jn not in joints:
                    continue
                parent = 0 if k == 0 else c[k - 1]
                joint, child = c[k], c[k + 1]
                ang = math.radians(degrees) * w[t]
                if ang < 0:
                    ang = -min(-ang, _bend_angle(P, parent, joint, child))
                P = _bend_joint(P, joint, child, c[k + 1:], n, ang,
                                axis=None if f == "thumb" else lateral)
        W[t] = P
    return w > 0


def handshape_spread(clean, hand, w, degrees=25.0):
    """Abduct (spread) index / ring / pinky away from the middle finger at the MCP."""
    W = clean[f"{hand}_world_body"]
    share = {"index": 1.0, "middle": 0.0, "ring": -0.5, "pinky": -1.0}
    for t in np.where(w > 0)[0]:
        P = W[t]
        if not np.isfinite(P).all():
            continue
        lateral = _unit(P[5] - P[17])          # pinky -> index direction
        for f, s in share.items():
            if s == 0:
                continue
            c = FINGER_CHAINS[f]
            b = P[c[1]] - P[c[0]]
            target = lateral * np.sign(s)
            axis = np.cross(b, target)
            if np.linalg.norm(axis) < 1e-9:
                continue
            P[c[1:]] = rotate(P[c[1:]], P[c[0]], axis, math.radians(degrees * abs(s)) * w[t])
        W[t] = P
    return w > 0


def handshape_thumb_tuck(clean, hand, w, degrees=50.0):
    """Thumb rotated at the CMC towards the middle-finger knuckle and flexed at
    MCP / IP towards the palm (thumb folded across the palm)."""
    W = clean[f"{hand}_world_body"]
    for t in np.where(w > 0)[0]:
        P = W[t]
        if not np.isfinite(P).all():
            continue
        n = palm_normal(P, hand)
        b = P[2] - P[1]
        axis = np.cross(b, P[9] - P[1])
        if np.linalg.norm(axis) > 1e-9:
            P[[2, 3, 4]] = rotate(P[[2, 3, 4]], P[1], axis, math.radians(degrees) * w[t])
        P = _bend_joint(P, 2, 3, [3, 4], n, math.radians(degrees / 2) * w[t])
        P = _bend_joint(P, 3, 4, [4], n, math.radians(degrees / 2) * w[t])
        W[t] = P
    return w > 0


def orientation_rotate(clean, hand, w, axis="forearm", degrees=60.0):
    """Rotate the whole hand: axis 'forearm' = wrist -> middle MCP (turns the
    palm), 'wrist' = flexion axis (tilts the fingers towards the palm side)."""
    W = clean[f"{hand}_world_body"]
    for t in np.where(w > 0)[0]:
        P = W[t]
        if not np.isfinite(P).all():
            continue
        f = P[9] - P[0]
        ax = f if axis == "forearm" else np.cross(f, palm_normal(P, hand))
        W[t] = rotate(P, P[0], ax, math.radians(degrees) * w[t])
    return w > 0


def location_shift(clean, hand, w, direction="down", distance=0.4):
    """Translate the hand by `distance` shoulder widths relative to the body.
    outward = away from the body midline on the hand's own side."""
    side = -1.0 if hand == "right" else 1.0          # +X is the signer's left
    vec = {"down": (0, -1), "up": (0, 1), "outward": (side, 0), "inward": (-side, 0)}[direction]
    B = clean[f"{hand}_body"]
    B += (np.asarray(vec, float) * distance)[None, None, :] * w[:, None, None]
    return w > 0


def _apply_path(clean, hand, target_fn, labels, active_range):
    """Move the hand so its palm centre follows target_fn(t, P) on the main
    movement segment; the displacement at the segment end is tapered back to 0
    over the remaining active frames (return to rest)."""
    B = clean[f"{hand}_body"]
    P = palm_centre(clean, hand)
    s, e, b = movement_segment(labels, active_range, palm_speed(clean, hand))
    delta = np.zeros((len(P), 2))
    for t in range(s, e + 1):
        if np.isfinite(P[t]).all():
            delta[t] = target_fn(t, P) - P[t]
    last = delta[e] if np.isfinite(P[e]).all() else next(
        (delta[t] for t in range(e, s - 1, -1) if np.isfinite(P[t]).all()), np.zeros(2))
    for t in range(e + 1, b + 1):
        delta[t] = last * (b - t + 1) / (b - e + 1)
    delta[~np.isfinite(P).all(axis=1)] = 0.0
    B += delta[:, None, :]
    mask = np.zeros(len(P), bool)
    mask[s:b + 1] = True
    return mask


def movement_amplitude(clean, hand, labels, active_range, scale=1.8):
    P0 = palm_centre(clean, hand)
    s, _, _ = movement_segment(labels, active_range, palm_speed(clean, hand))
    anchor = P0[s]
    return _apply_path(clean, hand, lambda t, P: anchor + scale * (P[t] - anchor), labels, active_range)


def movement_direction(clean, hand, labels, active_range, degrees=90.0):
    P0 = palm_centre(clean, hand)
    s, _, _ = movement_segment(labels, active_range, palm_speed(clean, hand))
    anchor = P0[s]
    a = math.radians(degrees)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return _apply_path(clean, hand, lambda t, P: anchor + R @ (P[t] - anchor), labels, active_range)


def movement_truncate(clean, hand, labels, active_range, fraction=0.35):
    s, e, _ = movement_segment(labels, active_range, palm_speed(clean, hand))
    stop = s + int(round(fraction * (e - s)))
    P0 = palm_centre(clean, hand).copy()
    while stop > s and not np.isfinite(P0[stop]).all():
        stop -= 1
    return _apply_path(clean, hand, lambda t, P: P0[min(t, stop)], labels, active_range)


def remap_frames(clean, idx):
    """Re-index every per-frame array (data AND masks) with `idx`."""
    T = clean["T"]
    idx = np.asarray(idx, int)
    out = {}
    for k, v in clean.items():
        if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == T and k not in (
                "body_x_axis", "body_up_axis"):
            out[k] = v[idx]
        else:
            out[k] = v
    n = len(idx)
    out["T"] = n
    out["frame_indices"] = np.arange(n)
    out["timestamps_ms"] = np.round(np.arange(n) * 1000.0 / clean["fps"]).astype(np.int64)
    return out


def repetition_index(labels, active_range, T, speed=None):
    """Back-and-forth repetition of the main movement: ... s..e, e-1..s, s+1..e ..."""
    s, e, _ = movement_segment(labels, active_range, speed)
    if e - s < 2:
        return None, None
    idx = list(range(0, e + 1)) + list(range(e - 1, s - 1, -1)) + list(range(s + 1, e + 1)) + list(range(e + 1, T))
    inserted = np.zeros(len(idx), bool)
    inserted[e + 1:e + 1 + 2 * (e - s)] = True
    region = np.zeros(len(idx), bool)
    region[s:e + 1 + 2 * (e - s)] = True
    return np.array(idx), region


def time_warp_index(T, factor):
    """factor < 1: faster (fewer frames); > 1: slower. Correct-sign augmentation."""
    n = max(2, int(round(T * factor)))
    return np.round(np.linspace(0, T - 1, n)).astype(int)


# ----------------------------------------------------------------------------
# catalogue of error specifications
# ----------------------------------------------------------------------------

SEVERITY_NAMES = {1: "mild", 2: "moderate", 3: "severe"}

CATALOGUE = {
    # component: [(type, {param: value per severity 1..3})]
    "handshape": [
        ("curl_fingers", {"degrees": (30, 50, 75)}),
        ("curl_index", {"degrees": (40, 65, 90)}),
        ("spread_fingers", {"degrees": (15, 25, 35)}),
        ("thumb_tuck", {"degrees": (30, 50, 70)}),
        ("straighten_fingers", {"degrees": (-25, -45, -70)}),
    ],
    "location": [
        ("shift_down", {"distance": (0.25, 0.45, 0.7)}),
        ("shift_up", {"distance": (0.25, 0.45, 0.7)}),
        ("shift_outward", {"distance": (0.25, 0.45, 0.7)}),
    ],
    "orientation": [
        ("rotate_forearm_pos", {"degrees": (35, 60, 90)}),
        ("rotate_forearm_neg", {"degrees": (-35, -60, -90)}),
        ("flex_wrist", {"degrees": (30, 45, 60)}),
    ],
    "movement": [
        ("amplitude_small", {"scale": (0.6, 0.4, 0.2)}),
        ("amplitude_large", {"scale": (1.5, 1.8, 2.2)}),
        ("direction", {"degrees": (60, 90, 180)}),
        ("truncate", {"fraction": (0.6, 0.4, 0.2)}),
        ("repeat", {}),
    ],
}
POSITIVE_AUGMENTATIONS = [("none", {}), ("time_warp", {"factor": 0.75}), ("time_warp", {"factor": 1.33})]


def spec(component, ttype, severity):
    params = dict(next(p for t, p in CATALOGUE[component] if t == ttype))
    return {"component": component, "type": ttype, "severity": severity,
            "params": {k: v[severity - 1] for k, v in params.items()}}


def apply_errors(raw, clean, hand, specs, seg_labels, active_range):
    """Apply a list of error specs to a copy of `clean`. Returns
    (modified clean, per-frame modified masks {component: (T',) bool}, notes).
    Frame re-mapping (repeat) is applied last and carried to all masks."""
    c = copy_clean(clean)
    T = c["T"]
    masks = {comp: np.zeros(T, bool) for comp in COMPONENTS}
    notes = []
    if active_range is None:
        raise ValueError("source hand has no active range")
    w = phase_weights(seg_labels, active_range, T)
    remap = None
    for sp in specs:
        comp, t, p = sp["component"], sp["type"], sp["params"]
        if comp == "handshape":
            if t == "curl_fingers":
                m = handshape_curl(c, hand, w, degrees=p["degrees"])
            elif t == "straighten_fingers":
                before = c[f"{hand}_world_body"].copy()
                m = handshape_curl(c, hand, w, degrees=p["degrees"])
                moved = np.nanmax(np.abs(c[f"{hand}_world_body"] - before))
                if not np.isfinite(moved) or moved < 1e-3:
                    notes.append("straighten_fingers had no effect (fingers already straight)")
            elif t == "curl_index":
                m = handshape_curl(c, hand, w, fingers=("index",), degrees=p["degrees"])
            elif t == "spread_fingers":
                m = handshape_spread(c, hand, w, degrees=p["degrees"])
            elif t == "thumb_tuck":
                m = handshape_thumb_tuck(c, hand, w, degrees=p["degrees"])
            else:
                raise ValueError(t)
        elif comp == "orientation":
            axis = "wrist" if t == "flex_wrist" else "forearm"
            m = orientation_rotate(c, hand, w, axis=axis, degrees=p["degrees"])
        elif comp == "location":
            m = location_shift(c, hand, w, direction=t.split("_")[1], distance=p["distance"])
        elif comp == "movement":
            if t.startswith("amplitude"):
                m = movement_amplitude(c, hand, seg_labels, active_range, scale=p["scale"])
            elif t == "direction":
                m = movement_direction(c, hand, seg_labels, active_range, degrees=p["degrees"])
            elif t == "truncate":
                m = movement_truncate(c, hand, seg_labels, active_range, fraction=p["fraction"])
            elif t == "repeat":
                remap = repetition_index(seg_labels, active_range, T, palm_speed(clean, hand))
                if remap[0] is None:
                    raise ValueError("movement segment too short to repeat")
                m = np.zeros(T, bool)
            else:
                raise ValueError(t)
        else:
            raise ValueError(comp)
        masks[comp] |= m & c[f"{hand}_valid"]
    if remap is not None:
        idx, region = remap
        c = remap_frames(c, idx)
        masks = {k: v[idx] for k, v in masks.items()}
        masks["movement"] = masks["movement"] | (region & c[f"{hand}_valid"])
    return c, masks, notes


def apply_time_warp(clean, factor):
    idx = time_warp_index(clean["T"], factor)
    return remap_frames(clean, idx)
