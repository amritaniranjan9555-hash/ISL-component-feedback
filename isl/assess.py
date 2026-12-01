"""
Assess one attempt against a sign's reference bank.

    raw landmarks -> isl.pipeline.process (same cleaning/features/segmentation
    as the references) -> isl.compare.compare_hand against every usable
    reference (per-component DTW) -> isl.scoring (bands vs reference
    variation) + isl.descriptors (interpretable differences for hints).

The returned dict is JSON-serialisable. `internals` keeps the per-reference
DTW results (alignment paths, step costs) and feature arrays, e.g. for
figures or for a later learned model (DL-2) that wants the same alignment and
component features.
"""

import json
from pathlib import Path

import numpy as np

from .compare import COMPONENTS, DEFAULT_COMPARE_PARAMS, UNITS, compare_hand
from .descriptors import FACE_POINTS, FINGERS, angle_deg, hand_descriptors
from .landmarks_io import PROJECT_DIR
from .pipeline import process, to_arrays
from .reference_bank import hand_quality, load_bank
from .scoring import SCORING_VERSION, descriptor_check, score_component

DESCRIPTOR_GROUPS = {
    "location": ["hold_y", "hold_x"] + [f"hold_dist_{p}" for p in FACE_POINTS],
    "movement": ["path_length", "extent_x", "extent_y", "active_duration_s"],
    "handshape": [f"flex_{f}" for f in FINGERS] + ["finger_spread", "thumb_index_gap"],
}


def _rel(path):
    try:
        return str(Path(path).resolve().relative_to(PROJECT_DIR))
    except (ValueError, OSError):
        return str(path)


def _mean_unit(vectors):
    V = np.array([v for v in vectors if v is not None])
    if not len(V):
        return None
    m = V.mean(axis=0)
    return (m / np.linalg.norm(m)).tolist()


def orientation_checks(learner, ref_desc):
    """Angle of the learner's mean palm normal / finger direction to the
    references' mean, compared with each reference's angle to the mean of the
    OTHER references (leave-one-out)."""
    out = {}
    for key in ("normal_mean", "finger_mean"):
        refs = [d.get(key) for d in ref_desc]
        idx = [i for i, v in enumerate(refs) if v is not None]
        target = _mean_unit(refs)
        loo = []
        for i in idx:
            others = _mean_unit([refs[j] for j in idx if j != i])
            loo.append(angle_deg(refs[i], others))
        value = angle_deg(learner.get(key), target)
        direction, severity = descriptor_check(value, loo)
        out[key.replace("_mean", "_angle_deg")] = {
            "value": value, "ref_median": float(np.median(loo)) if loo else None,
            "direction": "high" if direction == "high" else None,
            "severity": severity if direction == "high" else 0.0,
            "reference_mean_vector": target, "learner_vector": learner.get(key)}
    return out


def _load_reference_distribution(bank_path, params):
    """variability.json holds each reference's median distance to the other
    references (the "null" for scoring). It is only valid for the DTW
    parameters it was computed with, so a mismatch is an error rather than a
    silent comparison of incompatible numbers."""
    variability = json.loads((Path(bank_path) / "dtw" / "variability.json").read_text())
    if params != {k: variability["params"][k] for k in params}:
        raise ValueError(f"compare params {params} differ from those used for the reference "
                         f"distribution {variability['params']}; rerun scripts/reference_dtw.py")
    return variability


def _score_components(per_ref, null, quality, hand):
    """For each component: score the attempt's distances to all references
    against the reference distribution, plus diagnostics (closest reference,
    distance along the movement alignment, DTW status counts)."""
    reason = "; ".join(quality["reasons"])
    components = {}
    for c in COMPONENTS:
        dists = [res[c].distance for _, res in per_ref]           # None = unavailable for that reference
        sc = score_component(dists, list(null[c]["median_distance_to_other_refs"].values()),
                             quality_ok=quality["usable"],
                             quality_reason=f"attempt's {hand} hand: {reason}")
        sc["unit"] = UNITS[c]
        avail = [(d, r) for d, (r, _) in zip(dists, per_ref) if d is not None]
        if avail:
            d0, r0 = min(avail, key=lambda x: x[0])
            sc["closest_reference"] = r0["entry"]["source_path"]
            sc["closest_distance"] = d0
        if c != "movement":
            al = [res[c].extra.get("aligned_to_movement") for _, res in per_ref]
            al = [x for x in al if x is not None]
            sc["aligned_to_movement_median"] = float(np.median(al)) if al else None
        statuses = {}
        for _, res in per_ref:
            statuses[res[c].status] = statuses.get(res[c].status, 0) + 1
        sc["dtw_status_counts"] = statuses
        components[c] = sc
    return components


def _closest_alignment(per_ref, attempt_seg, hand):
    """Closest reference by MOVEMENT distance and the DTW path to it (shown
    in the alignment figure; also the alignment a learned model could reuse).
    Returns {} if no movement distance is available."""
    mv = [(res["movement"].distance, r, res) for r, res in per_ref if res["movement"].distance is not None]
    if not mv:
        return {}
    _, r0, res0 = min(mv, key=lambda x: x[0])
    ref_range = r0["seg"][hand]["active_range"]
    return {
        "closest_reference_by_movement": r0["entry"]["source_path"],
        "alignment_with_closest": {
            "path": res0["movement"].path.tolist(),
            "step_costs": res0["movement"].step_costs.tolist(),
            "attempt_active_range": list(attempt_seg["active_range"]) if attempt_seg["active_range"] else None,
            "reference_active_range": list(ref_range) if ref_range else None}}


def _descriptor_checks(arrays, hand, usable_refs):
    """Interpretable descriptors of the attempt vs the same descriptors of the
    references (Tukey fences, isl.scoring.descriptor_check). These only drive
    HINTS; bands come from DTW distances. The "key location point" is the
    face/body point the references' hands are closest to during holds."""
    learner = hand_descriptors(arrays, hand)
    ref_desc = [hand_descriptors(r["F"], hand) for r in usable_refs]
    checks = {}
    for group, names in DESCRIPTOR_GROUPS.items():
        for name in names:
            vals = [d.get(name) for d in ref_desc]
            direction, severity = descriptor_check(learner.get(name), vals)
            v = [x for x in vals if x is not None]
            checks[name] = {"group": group, "value": learner.get(name),
                            "ref_median": float(np.median(v)) if v else None,
                            "ref_q1_q3": [float(x) for x in np.percentile(v, [25, 75])] if v else None,
                            "direction": direction, "severity": severity}
    for name, chk in orientation_checks(learner, ref_desc).items():
        checks[name] = {"group": "orientation", **chk}
    meds = {p: checks[f"hold_dist_{p}"]["ref_median"] for p in FACE_POINTS
            if checks[f"hold_dist_{p}"]["ref_median"] is not None}
    key_point = min(meds, key=meds.get) if meds else None
    return {"learner": learner, "checks": checks, "key_location_point": key_point}


def _capture_note(quality, arrays, hand, role):
    """Recording-quality message for a hand that failed the quality check
    (None if the hand is fine). Kept separate from component feedback: it
    says what to fix in the RECORDING, not in the signing."""
    if quality["usable"]:
        return None
    if quality["active_range"] is None:
        labels = arrays[f"segment_labels_{hand}"]
        rested = bool((labels == "rest").mean() > 0.5)
        note = (f"Your {hand} hand stayed down (resting) during the recording."
                if rested else
                f"Your {hand} hand was not detected during the signing.")
    else:
        note = (f"Your {hand} hand was detected in only {100 * quality['active_coverage']:.0f}% of the "
                f"signing, so its results are not reliable. Make sure the hand stays clearly "
                f"visible (good light, not too fast, inside the camera frame).")
    if role == "secondary" and quality["active_range"] is None:
        note = ("Most reference signers use both hands for this sign. " + note)
    return note


def assess(raw, bank_path, exclude_source=None, compare_params=None, input_label=""):
    """Assess one attempt (raw landmark dict) against a reference bank.

    Args:
        raw: landmark dict (isl.landmarks_io.load_landmarks or a fresh extraction).
        bank_path: reference_bank/<id>_<sign> folder (with dtw/variability.json).
        exclude_source: inventory file_path to leave out of the references
            (leave-one-out when the attempt IS a reference); defaults to the
            raw file's source_path.
        compare_params: DTW settings; must match the reference distribution.
        input_label: free text shown in reports.
    Returns:
        result: JSON-serialisable dict - per hand (primary, and secondary for
            two-handed signs): quality, segments, per-component scores,
            closest-reference alignment, descriptor checks; plus capture notes.
        internals: feature arrays, clean dict and per-reference DTW results.
    """
    manifest, hs_std, refs = load_bank(bank_path)
    params = dict(DEFAULT_COMPARE_PARAMS, **(compare_params or {}))
    variability = _load_reference_distribution(bank_path, params)

    # identical processing to the references (isl.pipeline.process)
    clean, feats, segs = process(raw)
    arrays = to_arrays(raw, clean, feats, segs)
    exclude = exclude_source or str(raw.get("source_path", ""))

    result = {
        "sign": manifest["sign_name"], "sign_id": manifest["sign_id"],
        "bank": _rel(bank_path), "input": input_label, "excluded_source": exclude,
        "scoring_version": SCORING_VERSION, "compare_params": params,
        "two_handed_sign": manifest["two_handed"], "hands": {}, "capture_notes": [],
        "units": UNITS,
    }
    internals = {"arrays": arrays, "clean": clean, "per_reference": {}}
    roles = [("primary", manifest["primary_hand"])]
    if manifest["two_handed"]:
        roles.append(("secondary", manifest["secondary_hand"]))

    for role, hand in roles:
        quality = hand_quality(arrays, hand, manifest["criteria"])
        # references usable for THIS hand, minus the attempt itself if it is one
        key = "primary_hand" if role == "primary" else "secondary_hand"
        usable = [r for r in refs if r["entry"][key]["usable"]]
        self_excluded = any(r["entry"]["source_path"] == exclude for r in usable)
        usable = [r for r in usable if r["entry"]["source_path"] != exclude]
        per_ref = [(r, compare_hand(arrays, segs[hand], r["F"], r["seg"][hand], hand, hs_std, params))
                   for r in usable]
        internals["per_reference"][hand] = per_ref

        hand_rep = {"role": role, "quality": {k: v for k, v in quality.items() if k != "segments"},
                    "segments": quality["segments"], "n_usable_references": len(usable),
                    "self_excluded": self_excluded,
                    "components": _score_components(per_ref, variability["hands"][role]["components"],
                                                    quality, hand)}
        hand_rep.update(_closest_alignment(per_ref, segs[hand], hand))
        hand_rep["descriptors"] = _descriptor_checks(arrays, hand, usable)
        result["hands"][hand] = hand_rep

        note = _capture_note(quality, arrays, hand, role)
        if note:
            result["capture_notes"].append({"hand": hand, "role": role, "note": note})
    return result, internals
