"""
Error synthesis v2: all 9 signs, both hands, direction labels, v2 features.

Re-uses the tested transforms of isl/synthetic.py (finger joints, forearm and
wrist rotation, hand translation, path scaling/rotation/truncation,
repetition, time warp) and adds:

  * location shifts also move the pose ELBOW and WRIST of that arm (and the
    image-space hand), so the arm stays attached to the hand;
  * (movement "reversal" is NOT a separate type: frame reversal would make the
    hand jump; the 180-degree path rotation, movement.direction s3, covers it);
  * errors on the NON-DOMINANT hand (two-handed signs);
  * a wrist-depth series per hand carried through every transform, so vz stays
    consistent (scaled with the path, frozen by truncation, re-timed with the
    frames);
  * an explicit direction/magnitude record per error;
  * RAW (unnormalised) effect sizes per hand. Normalisation by natural
    variation is done PER FOLD from that fold's training clips only
    (normalise_effects), so no test-session statistics leak into labels.

Every sample records: which component, which hand (role), direction,
magnitude, severity level and which frames changed. These are synthetic
perturbations, not observed learner errors.
"""

import json
import numpy as np

from .dl2_data import normalise_effects, raw_effects  # noqa: F401  (normalise_effects: per fold)
from .features_v2 import ROLES, compute_features_v2, role_hands, wrist_depth
from .synthetic import (apply_time_warp, copy_clean, handshape_curl, handshape_spread, handshape_thumb_tuck,
                        location_shift, movement_amplitude, movement_direction, movement_segment,
                        movement_truncate, orientation_rotate, palm_speed, phase_weights, recompute,
                        remap_frames, repetition_index)

COMPONENTS = ("handshape", "location", "movement", "orientation")
TARGETS = [f"{r}.{c}" for r in ROLES for c in COMPONENTS]          # 8 label slots
POSE_ELBOW = {"left": 13, "right": 14}
POSE_WRIST = {"left": 15, "right": 16}

CATALOGUE = {
    "handshape": [("curl_fingers", {"degrees": (30, 50, 75)}), ("curl_index", {"degrees": (40, 65, 90)}),
                  ("spread_fingers", {"degrees": (15, 25, 35)}), ("thumb_tuck", {"degrees": (30, 50, 70)}),
                  ("straighten_fingers", {"degrees": (-25, -45, -70)})],
    "location": [("shift_down", {"distance": (0.25, 0.45, 0.7)}), ("shift_up", {"distance": (0.25, 0.45, 0.7)}),
                 ("shift_outward", {"distance": (0.25, 0.45, 0.7)}),
                 ("shift_inward", {"distance": (0.25, 0.45, 0.7)})],
    "orientation": [("rotate_forearm_pos", {"degrees": (35, 60, 90)}),
                    ("rotate_forearm_neg", {"degrees": (-35, -60, -90)}),
                    ("flex_wrist", {"degrees": (30, 45, 60)})],
    "movement": [("amplitude_small", {"scale": (0.6, 0.4, 0.2)}), ("amplitude_large", {"scale": (1.5, 1.8, 2.2)}),
                 ("direction", {"degrees": (60, 90, 180)}), ("truncate", {"fraction": (0.6, 0.4, 0.2)}),
                 ("repeat", {})],
}
SINGLE_LEVEL_TYPES = {"repeat"}           # no severity parameter -> generated once (level 2)


def spec(component, ttype, severity, role):
    params = dict(next(p for t, p in CATALOGUE[component] if t == ttype))
    return {"component": component, "type": ttype, "severity": severity, "role": role,
            "params": {k: v[severity - 1] for k, v in params.items()}}


# ----------------------------------------------------------------------------
# helpers that keep pose / image / depth consistent with the body-coordinate change
# ----------------------------------------------------------------------------

def _body_to_px_delta(clean, d_body):
    """Body-coordinate displacement (T, 2) in shoulder widths -> pixels (T, 2)."""
    x, u, s = clean["body_x_axis"], clean["body_up_axis"], clean["body_scale_px"]
    return (d_body[:, :1] * x[None, :] + d_body[:, 1:2] * u[None, :]) * s


def _carry_arm(clean, hand, before_body):
    """After a transform moved <hand>_body, move the pose elbow + wrist and the
    image-space hand landmarks by the same per-frame palm displacement."""
    PALM = [0, 5, 9, 13, 17]
    d = clean[f"{hand}_body"][:, PALM].mean(1) - before_body[:, PALM].mean(1)
    d = np.where(np.isfinite(d), d, 0.0)
    if not np.any(d):
        return
    for j in (POSE_ELBOW[hand], POSE_WRIST[hand]):
        clean["pose_body"][:, j] += d
        clean["pose_px"][:, j] += _body_to_px_delta(clean, d)
    clean[f"{hand}_px"] += _body_to_px_delta(clean, d)[:, None, :]


def _depth_follow_path(clean, hand, seg, fn):
    """Apply a scalar path transform fn(t, depth) on the main movement segment
    seg = (s, e, b) of the depth series (the SAME segment the 2-D transform
    used), tapering the change back to zero after e (like _apply_path)."""
    key = f"{hand}_depth"
    D = clean[key]
    s, e, b = seg
    new = D.copy()
    for t in range(s, e + 1):
        if np.isfinite(D[t]):
            new[t] = fn(t, D)
    last = (new[e] - D[e]) if np.isfinite(D[e]) else 0.0
    for t in range(e + 1, b + 1):
        if np.isfinite(D[t]):
            new[t] = D[t] + last * (b - t + 1) / (b - e + 1)
    clean[key] = new


# ----------------------------------------------------------------------------
# applying a list of specs
# ----------------------------------------------------------------------------

def apply_specs(clean, roles, segs, specs):
    """Apply error specs (any role) to a copy of `clean`. Returns
    (modified clean, modified-frame masks {target: (T',) bool}, directions)."""
    c = copy_clean(clean)
    T = c["T"]
    masks = {t: np.zeros(T, bool) for t in TARGETS}
    directions = []
    remap = None
    for sp in specs:
        role, comp, ttype, p = sp["role"], sp["component"], sp["type"], sp["params"]
        hand = roles[role]
        labels, ar = segs[hand]["labels"], segs[hand]["active_range"]
        if ar is None:
            raise ValueError(f"{role} hand has no active range")
        w = phase_weights(labels, ar, T)
        if comp == "handshape":
            fingers = ("index",) if ttype == "curl_index" else ("index", "middle", "ring", "pinky")
            if ttype in ("curl_fingers", "curl_index", "straighten_fingers"):
                m = handshape_curl(c, hand, w, fingers=fingers, degrees=p["degrees"])
            elif ttype == "spread_fingers":
                m = handshape_spread(c, hand, w, degrees=p["degrees"])
            else:
                m = handshape_thumb_tuck(c, hand, w, degrees=p["degrees"])
            directions.append({"target": f"{role}.{comp}", "kind": ttype, "degrees": p["degrees"],
                               "fingers": list(fingers) if "curl" in ttype or "straighten" in ttype else None})
        elif comp == "orientation":
            axis = "wrist" if ttype == "flex_wrist" else "forearm"
            m = orientation_rotate(c, hand, w, axis=axis, degrees=p["degrees"])
            directions.append({"target": f"{role}.{comp}", "kind": ttype, "axis": axis, "degrees": p["degrees"]})
        elif comp == "location":
            before = c[f"{hand}_body"].copy()
            direction = ttype.split("_")[1]
            m = location_shift(c, hand, w, direction=direction, distance=p["distance"])
            _carry_arm(c, hand, before)
            side = -1.0 if hand == "right" else 1.0
            vec = {"down": (0, -1), "up": (0, 1), "outward": (side, 0), "inward": (-side, 0)}[direction]
            directions.append({"target": f"{role}.{comp}", "kind": ttype, "unit": "shoulder_widths",
                               "vector": [vec[0] * p["distance"], vec[1] * p["distance"]]})
        elif comp == "movement":
            before = c[f"{hand}_body"].copy()
            seg = movement_segment(labels, ar, palm_speed(c, hand))
            if ttype.startswith("amplitude"):
                d_anchor = c[f"{hand}_depth"][seg[0]]
                m = movement_amplitude(c, hand, labels, ar, scale=p["scale"])
                if np.isfinite(d_anchor):
                    _depth_follow_path(c, hand, seg, lambda t, D: d_anchor + p["scale"] * (D[t] - d_anchor))
                info = {"scale": p["scale"]}
            elif ttype == "direction":
                m = movement_direction(c, hand, labels, ar, degrees=p["degrees"])
                info = {"rotation_deg": p["degrees"]}
            elif ttype == "truncate":
                stop = seg[0] + int(round(p["fraction"] * (seg[1] - seg[0])))
                m = movement_truncate(c, hand, labels, ar, fraction=p["fraction"])
                D0 = c[f"{hand}_depth"].copy()
                _depth_follow_path(c, hand, seg, lambda t, D: D0[min(t, stop)] if np.isfinite(D0[min(t, stop)])
                                   else D[t])
                info = {"fraction": p["fraction"]}
            elif ttype == "repeat":
                remap = (repetition_index(labels, ar, T, palm_speed(clean, hand)), hand, f"{role}.{comp}")
                if remap[0][0] is None:
                    raise ValueError("movement segment too short to repeat")
                m = np.zeros(T, bool)
                info = {"repeat": True}
            else:
                raise ValueError(ttype)
            _carry_arm(c, hand, before)
            directions.append({"target": f"{role}.{comp}", "kind": ttype, **info})
        else:
            raise ValueError(comp)
        masks[f"{role}.{comp}"] |= m & c[f"{hand}_valid"]
    if remap is not None:                    # frame re-mapping last; region is on the NEW timeline
        (idx, region), hand, target = remap
        c = remap_frames(c, idx)
        masks = {k: v[idx] for k, v in masks.items()}
        masks[target] |= region & c[f"{hand}_valid"]
    return c, masks, directions


# ----------------------------------------------------------------------------
# one clip -> all samples
# ----------------------------------------------------------------------------

def variant_list(two_handed, rng, n_multi=6):
    out = [("positive", "none", [], None), ("positive", "timewarp0.75", [], 0.75),
           ("positive", "timewarp1.33", [], 1.33)]
    for comp, types in CATALOGUE.items():
        for ttype, _ in types:
            levels = [2] if ttype in SINGLE_LEVEL_TYPES else [1, 2, 3]
            for s in levels:
                out.append(("single", f"dominant.{comp}.{ttype}.s{s}", [spec(comp, ttype, s, "dominant")], None))
    if two_handed:
        for comp in ("handshape", "location", "orientation"):
            for ttype, _ in CATALOGUE[comp]:
                for s in (2, 3):
                    out.append(("single", f"nondominant.{comp}.{ttype}.s{s}",
                                [spec(comp, ttype, s, "nondominant")], None))
    for k in range(n_multi):
        comps = rng.sample(list(COMPONENTS), rng.choice([2, 2, 3]))
        specs = []
        for comp in sorted(comps, key=COMPONENTS.index):
            ttype = rng.choice([t for t, _ in CATALOGUE[comp] if t not in SINGLE_LEVEL_TYPES
                                and t != "straighten_fingers"])
            specs.append(spec(comp, ttype, rng.choice([2, 3]), "dominant"))
        out.append(("multi", f"multi{k}." + "+".join(f"{s['component']}.{s['type']}.s{s['severity']}"
                                                    for s in specs), specs, None))
    return out


NATURAL_RANGES = {            # small, signer-style variation (screened per fold: effect < 1x natural spread)
    "location": ("shift", (0.03, 0.15)),                  # shoulder widths, random direction
    "handshape": ("curl_fingers", (-12.0, 12.0)),         # degrees (negative = straighter)
    "handshape_spread": ("spread_fingers", (-8.0, 8.0)),
    "orientation": ("rotate_forearm_pos", (-15.0, 15.0)),
    "orientation_wrist": ("flex_wrist", (-10.0, 10.0)),
}


def natural_variant_list(two_handed, rng, n=10):
    """Correct-sign variants: 1-3 small changes (any component, either hand of a
    two-handed sign), labelled CORRECT. Whether a variant is really inside
    natural variation is decided per fold at load time (isl.model.data)."""
    roles = ["dominant", "nondominant"] if two_handed else ["dominant"]
    out = []
    for k in range(n):
        specs = []
        for key in rng.sample(list(NATURAL_RANGES), rng.choice([1, 2, 3])):
            ttype, (lo, hi) = NATURAL_RANGES[key]
            comp = key.split("_")[0]
            role = rng.choice(roles)
            if comp == "location":
                ttype = "shift_" + rng.choice(["down", "up", "outward", "inward"])
                params = {"distance": rng.uniform(lo, hi)}
            else:
                params = {"degrees": rng.uniform(lo, hi)}
            specs.append({"component": comp, "type": ttype, "severity": 0, "role": role, "params": params})
        out.append(("natural", f"natural{k}", specs, None))
    return out


def generate_for_clip(raw, clean, feats, segs, dominant, two_handed, rng, variants=None):
    """All synthetic samples for one clip (as a list of dicts). `variants`
    defaults to variant_list (errors + positives)."""
    roles = role_hands(dominant)
    base = copy_clean(clean)
    for hand in ("left", "right"):
        base[f"{hand}_depth"] = wrist_depth(raw, clean, hand)
    _, _, src_arrays = recompute(raw, base)
    samples = []
    for kind, tag, specs, warp in (variants if variants is not None else variant_list(two_handed, rng)):
        rec = {"tag": tag, "kind": kind, "specs": specs}
        try:
            if kind == "positive":
                c = apply_time_warp(base, warp) if warp else base
                masks = {t: np.zeros(c["T"], bool) for t in TARGETS}
                directions = []
            else:
                c, masks, directions = apply_specs(base, roles, segs, specs)
            feats_c, segs_c, arrays_c = recompute(raw, c)
            F2 = compute_features_v2(raw, c, feats_c, dominant)
            err = specs if kind in ("single", "multi") else []        # "natural" variants are correct
            labels = np.array([int(any(f"{s['role']}.{s['component']}" == t for s in err)) for t in TARGETS])
            severity = np.array([max([s["severity"] for s in err if f"{s['role']}.{s['component']}" == t],
                                     default=0) for t in TARGETS])
            rec.update({
                "status": "ok", "X": F2["X"], "M": F2["M"],
                "modified": np.stack([masks[t] for t in TARGETS], axis=1),
                "labels": labels, "severity": severity, "directions": directions,
                "raw_effects": {role: raw_effects(src_arrays, arrays_c, hand) for role, hand in roles.items()},
                "segment_labels_dominant": segs_c[roles["dominant"]]["labels"],
                "T": c["T"]})
        except Exception as exc:          # a transform that is not applicable to this clip
            rec.update({"status": f"skipped: {type(exc).__name__}: {exc}"})
        samples.append(rec)
    return samples


def to_bundle(samples):
    """Concatenate a clip's samples into npz-ready arrays (no pickle)."""
    ok = [s for s in samples if s["status"] == "ok"]
    offsets = np.cumsum([0] + [s["T"] for s in ok])
    meta = [{"tag": s["tag"], "kind": s["kind"], "specs": s["specs"], "directions": s["directions"],
             "raw_effects": s["raw_effects"]} for s in ok]
    return {
        "X": np.concatenate([s["X"] for s in ok]).astype(np.float32),
        "M": np.concatenate([s["M"] for s in ok]),
        "modified": np.concatenate([s["modified"] for s in ok]),
        "segment_labels_dominant": np.concatenate([s["segment_labels_dominant"] for s in ok]),
        "offsets": offsets.astype(np.int64),
        "labels": np.stack([s["labels"] for s in ok]).astype(np.int8),
        "severity": np.stack([s["severity"] for s in ok]).astype(np.int8),
        "tags": np.array([s["tag"] for s in ok]),
        "kinds": np.array([s["kind"] for s in ok]),
        "meta_json": np.array(json.dumps(meta)),
        "targets": np.array(TARGETS),
        "skipped_json": np.array(json.dumps([{"tag": s["tag"], "status": s["status"]}
                                             for s in samples if s["status"] != "ok"])),
    }


# ----------------------------------------------------------------------------
# per-fold label quality (applied at load time, never stored in the bundle)
# ----------------------------------------------------------------------------

def label_status(meta, spreads, ratio=None):
    """Effect ratios and label status per target for ONE sample.
    meta: one entry of the bundle's meta_json; spreads: {role: reference_spread
    of that fold's TRAINING clips}. A labelled target whose measured effect is
    below `ratio` x natural spread is 'ambiguous' (it may look like normal
    variation); 'unmeasured' if the effect could not be measured."""
    from .dl2_data import AMBIGUITY_RATIO
    ratio = AMBIGUITY_RATIO if ratio is None else ratio
    labelled = {f"{s['role']}.{s['component']}" for s in meta["specs"]}
    out = {}
    for role, raw in meta["raw_effects"].items():
        eff = normalise_effects(raw, spreads[role]) if spreads.get(role) else {}
        for comp in COMPONENTS:
            t = f"{role}.{comp}"
            e = eff.get(comp)
            status = ("unmeasured" if e is None else "ambiguous" if e < ratio else "clear") \
                if t in labelled else "negative"
            out[t] = {"effect": e, "status": status}
    return out


def load_bundle(path):
    """Bundle .npz -> list of samples (X, M, modified, labels, severity, meta)."""
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    meta = json.loads(str(d["meta_json"]))
    off = d["offsets"]
    out = []
    for i, m in enumerate(meta):
        a, b = off[i], off[i + 1]
        out.append({"X": d["X"][a:b], "M": d["M"][a:b], "modified": d["modified"][a:b],
                    "segment_labels_dominant": d["segment_labels_dominant"][a:b],
                    "labels": d["labels"][i], "severity": d["severity"][i], "meta": m})
    return out, {k: d[k] for k in ("source_path", "sign_id", "sign_name", "session", "dominant_hand")
                 if k in d}
