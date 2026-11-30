"""
DL-2 data preparation helpers: source selection with recording sessions,
measured error effects / label ambiguity, and DTW-aligned feature pairs.

Aligned pair (see dl2_data/SCHEMA.md): for an attempt A and a reference R of
the same sign, the existing movement DTW (isl.compare.compare_hand, primary
hand, active range only) gives a path of (i_k, j_k). At every step k we store
the full per-frame feature vector of A at frame i_k and of R at frame j_k.

Per-frame feature vector (FEATURE_NAMES, 103 values), hands ordered by ROLE
(primary, secondary) so different signs line up:
    for role in (primary, secondary):
        handshape (29) | location (7) | movement (9) | orientation (6)   = 51
    hand_distance (1)
Masks per step and side (MASK_NAMES, 9): component validity for each role
(4 x 2) + hand_distance. Invalid values are stored as NaN; a loader must
replace them (e.g. with 0) AND pass the mask to the model.
"""

import csv
import json
import math
from pathlib import Path

import numpy as np

from .compare import DEFAULT_COMPARE_PARAMS, compare_hand
from .descriptors import FINGERS, hand_descriptors
from .features import HANDSHAPE_NAMES, LOCATION_NAMES, MOVEMENT_NAMES, ORIENTATION_NAMES
from .landmarks_io import PROJECT_DIR, feature_path, load_npz, read_inventory, rows_for_sign
from .pipeline import seg_from_arrays
from .reference_bank import DEFAULT_CRITERIA, choose_primary_hand, hand_quality

GROUPS = [("handshape", HANDSHAPE_NAMES), ("location", LOCATION_NAMES),
          ("movement", MOVEMENT_NAMES), ("orientation", ORIENTATION_NAMES)]
ROLES = ("primary", "secondary")
FEATURE_NAMES = [f"{role}.{g}.{n}" for role in ROLES for g, names in GROUPS for n in names] + ["hand_distance"]
MASK_NAMES = [f"{role}.{g}" for role in ROLES for g, _ in GROUPS] + ["hand_distance"]
AMBIGUITY_RATIO = 2.0          # provisional: effect must exceed 2x natural spread
SESSIONS_CSV = PROJECT_DIR / "reports" / "recording_sessions.csv"


def load_sessions():
    if not SESSIONS_CSV.exists():
        raise FileNotFoundError("run scripts/recover_sessions.py first")
    return {r["file_path"]: r["session_id"] for r in csv.DictReader(open(SESSIONS_CSV))}


def sign_sources(sign):
    """All videos of one sign with features, quality and session; primary hand
    chosen exactly as in scripts/build_reference_bank.py."""
    rows = rows_for_sign(read_inventory(), sign)
    sessions = load_sessions()
    items = []
    for r in rows:
        F = load_npz(feature_path(r["file_path"]))
        q = {h: hand_quality(F, h, DEFAULT_CRITERIA) for h in ("left", "right")}
        items.append({"file_path": r["file_path"], "stem": Path(r["file_path"]).stem,
                      "sign_id": r["sign_id"], "sign_name": r["sign_name"],
                      "session": sessions.get(r["file_path"], "unknown"), "F": F, "quality": q})
    primary, secondary, two_handed, counts = choose_primary_hand([i["quality"] for i in items])
    for i in items:
        i["usable"] = bool(i["quality"][primary]["usable"] and float(i["F"]["pose_valid"].mean()) >= 0.9)
        i["seg"] = {h: seg_from_arrays(i["F"], h) for h in ("left", "right")}
    return items, {"primary": primary, "secondary": secondary, "two_handed": two_handed,
                   "usable_counts": counts}


# ----------------------------------------------------------------------------
# measured effects
# ----------------------------------------------------------------------------

def _mad(values):
    """Median absolute deviation, floored at 5% of the median magnitude so a
    near-constant reference set cannot produce a near-zero divisor."""
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], float)
    if len(v) < 3:
        return None
    mad = np.median(np.abs(v - np.median(v)))
    return max(mad, 0.05 * np.median(np.abs(v)) + 1e-6)


def _ang(u, v):
    if u is None or v is None:
        return None
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(u, v))))))


def reference_spread(ref_items, hand):
    """Natural variation among references, per component, in the units used by
    effect_ratios()."""
    D = [hand_descriptors(r["F"], hand) for r in ref_items]
    hold = np.array([(d["hold_x"], d["hold_y"]) for d in D if "hold_x" in d])
    med = np.median(hold, axis=0)
    loc = float(np.median(np.linalg.norm(hold - med, axis=1)))
    hs = {k: _mad([d.get(k) for d in D]) for k in [f"flex_{f}" for f in FINGERS] + ["finger_spread", "thumb_index_gap"]}
    normals = [d.get("normal_mean") for d in D if d.get("normal_mean") is not None]
    fingers = [d.get("finger_mean") for d in D if d.get("finger_mean") is not None]

    def loo(vecs):
        out = []
        for i, v in enumerate(vecs):
            others = np.mean([u for j, u in enumerate(vecs) if j != i], axis=0)
            out.append(_ang(v, others / np.linalg.norm(others)))
        return float(np.median(out)) if out else None
    core = []
    for i, r in enumerate(ref_items):
        for s in ref_items[i + 1:]:
            if r.get("session") != s.get("session"):
                d = core_movement_distance(r["F"], s["F"], hand)
                if d is not None:
                    core.append(d)
    return {"location_hold_radius": max(loc, 1e-3), "handshape_mad": hs,
            "orientation_normal_loo_deg": loo(normals), "orientation_finger_loo_deg": loo(fingers),
            "movement_core_dtw_median": float(np.median(core)) if core else None}


def core_mask(F, hand):
    from .synthetic import core_range
    seg = seg_from_arrays(F, hand)
    T = len(F["pose_valid"])
    m = np.zeros(T, bool)
    cr = core_range(F[f"segment_labels_{hand}"], seg["active_range"], F[f"movement_{hand}"][:, 6])
    if cr is not None:
        m[cr[0]:cr[1] + 1] = True
    return m


def core_movement_distance(FA, FB, hand, window=0.25):
    """Movement DTW restricted to the lexical core (first hold .. last hold),
    trajectories centred on their own core mean. Speed-invariant; ignores the
    shared rise-from-rest / return-to-rest transitions."""
    from .dtw import dtw_sequences, euclidean
    out = []
    for F in (FA, FB):
        m = core_mask(F, hand)
        v = F[f"movement_{hand}_valid"] & m
        P = F[f"movement_{hand}"][:, :2].copy()
        if v.sum() < 3:
            return None
        P -= P[v].mean(axis=0)
        out.append((P, v, m))
    (PA, vA, mA), (PB, vB, mB) = out
    r = dtw_sequences(PA, PB, vA, vB, euclidean, window=window, consider_a=mA, consider_b=mB,
                      min_frames=3, min_coverage=0.4)
    return r.distance


def raw_effects(src_F, att_F, hand):
    """UNNORMALISED change from source to attempt for one hand (None = not
    measurable). Kept raw so that it can be normalised per fold
    (normalise_effects) with spreads from that fold's training clips only."""
    a, b = hand_descriptors(src_F, hand), hand_descriptors(att_F, hand)
    out = {"location_hold_shift": None, "handshape_deltas": {}, "orientation_normal_deg": None,
           "orientation_finger_deg": None, "movement_core_dtw": None}
    if "hold_x" in a and "hold_x" in b:
        out["location_hold_shift"] = float(math.hypot(b["hold_x"] - a["hold_x"], b["hold_y"] - a["hold_y"]))
    for k in [f"flex_{f}" for f in FINGERS] + ["finger_spread", "thumb_index_gap"]:
        if k in a and k in b:
            out["handshape_deltas"][k] = float(abs(b[k] - a[k]))
    out["orientation_normal_deg"] = _ang(a.get("normal_mean"), b.get("normal_mean"))
    out["orientation_finger_deg"] = _ang(a.get("finger_mean"), b.get("finger_mean"))
    out["movement_core_dtw"] = core_movement_distance(src_F, att_F, hand)
    return out


def normalise_effects(raw, spread):
    """raw_effects() / natural spread (reference_spread()) -> ratio per component."""
    out = {"location": (float(raw["location_hold_shift"] / spread["location_hold_radius"])
                        if raw["location_hold_shift"] is not None else None)}
    hs = [v / spread["handshape_mad"][k] for k, v in raw["handshape_deltas"].items()
          if spread["handshape_mad"].get(k)]
    out["handshape"] = float(max(hs)) if hs else None
    ori = []
    for key, sk in (("orientation_normal_deg", "orientation_normal_loo_deg"),
                    ("orientation_finger_deg", "orientation_finger_loo_deg")):
        if raw[key] is not None and spread[sk]:
            ori.append(raw[key] / spread[sk])
    out["orientation"] = float(max(ori)) if ori else None
    d = raw["movement_core_dtw"]
    out["movement"] = (float(d / spread["movement_core_dtw_median"])
                       if d is not None and spread["movement_core_dtw_median"] else None)
    return out


def effect_ratios(src_F, att_F, hand, spread):
    """How far the attempt moved from its source, per component, in units of
    the references' natural spread (None if not measurable)."""
    return normalise_effects(raw_effects(src_F, att_F, hand), spread)


# ----------------------------------------------------------------------------
# aligned pairs
# ----------------------------------------------------------------------------

def frame_matrix(F, roles):
    """(T, 103) features and (T, 9) masks, hands ordered by role."""
    cols, masks = [], []
    for role in ROLES:
        h = roles[role]
        for g, _ in GROUPS:
            cols.append(F[f"{g}_{h}"].astype(np.float32))
            masks.append(F[f"{g}_{h}_valid"])
    cols.append(F["hand_distance"][:, None].astype(np.float32))
    masks.append(F["hand_distance_valid"])
    X = np.concatenate(cols, axis=1)
    M = np.stack(masks, axis=1).astype(bool)
    return X, M


def align_pair(att_F, att_seg, ref_F, ref_seg, roles, handshape_std, params=None):
    """Movement-DTW alignment on the primary hand (existing compare_hand) and
    the aligned feature/mask arrays. Returns None if alignment is unavailable."""
    p = dict(DEFAULT_COMPARE_PARAMS, **(params or {}))
    hand = roles["primary"]
    res = compare_hand(att_F, att_seg[hand], ref_F, ref_seg[hand], hand, handshape_std, p)
    mv = res["movement"]
    if mv.path is None:
        return None, res
    XA, MA = frame_matrix(att_F, roles)
    XR, MR = frame_matrix(ref_F, roles)
    i, j = mv.path[:, 0], mv.path[:, 1]
    return {"path": mv.path.astype(np.int32), "step_cost": mv.step_costs.astype(np.float32),
            "attempt_x": XA[i], "attempt_mask": MA[i], "reference_x": XR[j], "reference_mask": MR[j],
            "movement_distance": float(mv.distance)}, res


def handshape_std():
    return np.array(json.loads((PROJECT_DIR / "features" / "handshape_scaler.json").read_text())["std"])


def fold_masks(attempt_session, reference_session, fold):
    """Leave-one-session-out split of pairs for held-out session `fold`.
    test : attempt from `fold` (its references are from other sessions by
           construction).
    train: neither the attempt nor the reference comes from `fold`.
    Pairs with a reference from `fold` but an attempt from elsewhere are in
    neither set (they would leak the held-out signer into training)."""
    a = np.asarray(attempt_session)
    r = np.asarray(reference_session)
    test = a == fold
    train = (a != fold) & (r != fold)
    return train, test
