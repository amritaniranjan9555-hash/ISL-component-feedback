#!/usr/bin/env python3
"""
Phase C: directional accuracy of the EXISTING measured descriptor hints
(isl/assess.py _descriptor_checks + isl/scoring.py descriptor_check +
isl/feedback.py _hint) for handshape and orientation. Analysis only: no hint
is enabled in the app by this script.

Rules fixed BEFORE running (committed with this script, 2026-11-21):

Data
  * Attempts: synthetic samples of fold 5's VALIDATION session (loso6 fold 5,
    session S1), regenerated deterministically from their stored perturbation
    specs (isl.synthesis_v2.apply_specs; checked against the stored v2 features).
  * Included: single-component handshape or orientation errors, either hand,
    label status "clear" under fold 5's spreads (fitted on its training clips).
    Ambiguous samples are reported separately and NOT used for the gates.
  * Reference statistics: usable REAL clips of the same sign from fold 5's
    TRAINING sessions (S2-S5) only -- never validation or test clips.
  * Excluded (counted): perturbed hand not usable (isl.reference_bank.hand_quality),
    descriptor not measurable, hint type not produced.

Hint types (16): flex_<finger> {more bent | straighter} x 5, finger_spread
  {more spread | closer}, thumb_index_gap {further | closer}, palm normal
  ("faces more <dir>"), finger direction ("points more <dir>"). Hints are taken
  for the PERTURBED hand and the PERTURBED component's group only.

Ground truth = the change the perturbation actually made on that clip
  (attempt minus the SAME clip unperturbed):
  * scalar hint (high/low): delta = d(attempt) - d(source).
      unverifiable if |delta| < 0.25 x IQR of the reference values;
      correct if sign(delta) matches the hint direction; wrong if opposite.
  * orientation hint: the named axis phrases of isl.descriptors.describe_direction
      (learner vector); dv = v(attempt) - v(source) (mean unit vectors).
      An axis is verifiable if |dv[axis]| >= 0.05. Unverifiable if no named axis
      is verifiable (or "in a mixed direction"); wrong if any verifiable named
      axis moved the opposite way; correct otherwise.

Rates per hint type, denominator = ALL emitted hints of that type (unverifiable
  hints count against agreement but not as wrong):
    direction agreement = correct / emitted;  wrong-direction = wrong / emitted.

Gates (team, 2026-11-21): agreement >= 0.80 AND wrong-direction <= 0.10.
  Evaluated on the DISPLAY condition: hints on samples where the TCN (tcn_v3
  bundle) flags that hand x component as "possible difference". Unconditional
  rates (all clear samples) are reported alongside. Additional conservative rule
  (mine): at least 20 emitted hints in the display condition, otherwise
  "insufficient data" (= not enabled).

Also reported (not gated): hint firing on CORRECT samples (untouched real clips
  and time-warped copies of the validation clips); agreement of the TCN
  error-type output with the hint (secondary cross-check only -- both use the
  same landmarks, so they are NOT independent confirmation).

Output: reports/hints/direction_hint_validation.json and .md
    python scripts/validate_direction_hints.py         (compute node or login node; NumPy + PyTorch CPU)
"""

import collections
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402

from isl.assess import _descriptor_checks  # noqa: E402
from isl.dl2_data import sign_sources  # noqa: E402
from isl.descriptors import FINGERS, describe_direction, hand_descriptors  # noqa: E402
from isl.features_v2 import compute_features_v2, role_hands, wrist_depth  # noqa: E402
from isl.landmarks_io import landmark_path, load_landmarks  # noqa: E402
from isl.model.infer import Bundle, TARGETS, calibrated_targets, model_outputs  # noqa: E402
from isl.pipeline import process  # noqa: E402
from isl.reference_bank import DEFAULT_CRITERIA, hand_quality  # noqa: E402
from isl.synthesis_v2 import apply_specs, label_status, load_bundle  # noqa: E402
from isl.synthetic import apply_time_warp, copy_clean, recompute  # noqa: E402

FOLD, SCHEME = 5, "loso6"
AGREE_MIN, WRONG_MAX, MIN_N = 0.80, 0.10, 20
SCALAR_EPS_IQR, AXIS_EPS = 0.25, 0.05
HS_NAMES = [f"flex_{f}" for f in FINGERS] + ["finger_spread", "thumb_index_gap"]
ORI_NAMES = {"normal_angle_deg": "normal_mean", "finger_angle_deg": "finger_mean"}
AXES = {"away from you (forwards)": (2, 1), "towards you": (2, -1), "upwards": (1, 1), "downwards": (1, -1),
        "to your left": (0, 1), "to your right": (0, -1)}
SCALAR_WORDS = {"flex": ("more bent", "straighter"), "finger_spread": ("more spread", "closer together"),
                "thumb_index_gap": ("further from index", "closer to index")}
# TCN error-type categories consistent with each hint (secondary cross-check only)
ETYPE_CONSISTENT = {("flex", "high"): {"curl_fingers", "curl_index", "thumb_tuck"},
                    ("flex", "low"): {"straighten_fingers"},
                    ("finger_spread", "high"): {"spread_fingers"}, ("finger_spread", "low"): set(),
                    ("thumb_index_gap", "high"): set(), ("thumb_index_gap", "low"): {"thumb_tuck"},
                    ("orientation", None): {"rotate_forearm_pos", "rotate_forearm_neg", "flex_wrist"}}


def hint_type(name, direction):
    if name in ORI_NAMES:
        return "palm_faces_more" if name == "normal_angle_deg" else "fingers_point_more"
    base = "flex" if name.startswith("flex_") else name
    word = SCALAR_WORDS[base][0 if direction == "high" else 1]
    return f"{name}:{word}"


def emitted_hints(checks, comp):
    """Hints the existing implementation would produce for one component (all
    checks with a direction, as in isl/feedback.component_feedback, without the
    2-hint cap so every hint type is evaluated)."""
    out = []
    for name, c in checks.items():
        if not c.get("direction") or c["group"] != comp:
            continue
        if comp == "orientation" and name not in ORI_NAMES:
            continue
        if comp == "handshape" and name not in HS_NAMES:
            continue
        out.append((name, c))
    return out


def judge(name, chk, att_desc, src_desc, ref_vals):
    """'correct' / 'wrong' / 'unverifiable' (pre-declared rules)."""
    if name in ORI_NAMES:
        key = ORI_NAMES[name]
        va, vs = att_desc.get(key), src_desc.get(key)
        words = describe_direction(chk.get("learner_vector"), None)
        if va is None or vs is None or words in (None, "in a mixed direction"):
            return "unverifiable"
        dv = np.asarray(va) - np.asarray(vs)
        verdicts = []
        for phrase in words.split(" and "):
            axis, sign = AXES[phrase]
            if abs(dv[axis]) >= AXIS_EPS:
                verdicts.append(sign * dv[axis] > 0)
        if not verdicts:
            return "unverifiable"
        return "correct" if all(verdicts) else "wrong"
    a, s = att_desc.get(name), src_desc.get(name)
    v = [x for x in ref_vals if x is not None and np.isfinite(x)]
    if a is None or s is None or len(v) < 2:
        return "unverifiable"
    iqr = float(np.subtract(*np.percentile(v, [75, 25])))
    delta = a - s
    if abs(delta) < SCALAR_EPS_IQR * max(iqr, 1e-9):
        return "unverifiable"
    return "correct" if (delta > 0) == (chk["direction"] == "high") else "wrong"


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def main():
    torch.set_num_threads(4)
    bundle = Bundle(ROOT / "models" / "tcn_v3_bundle" / "manifest.json")
    assert bundle.manifest["fold"] == FOLD and bundle.manifest["scheme"] == SCHEME
    folds = json.loads((ROOT / "configs" / f"folds_{SCHEME}.json").read_text())
    role = folds["folds"][FOLD]["role"]
    spreads = json.loads((ROOT / "dl2_data" / "synth_v2" / f"spreads_{SCHEME}.json").read_text())
    sessions = {r["file_path"]: r["session_id"] for r in csv.DictReader(open(ROOT / "reports" / "recording_sessions.csv"))}
    roles = role_hands("right")

    # results[condition][hint_type] -> Counter(correct/wrong/unverifiable)
    res = {"display": collections.defaultdict(collections.Counter), "all_clear": collections.defaultdict(collections.Counter),
           "ambiguous": collections.defaultdict(collections.Counter)}
    by_hand = collections.defaultdict(collections.Counter)
    excl = collections.Counter()
    on_correct = collections.defaultdict(collections.Counter)      # hint firing on correct samples
    n_correct_samples = collections.Counter()
    etype = collections.defaultdict(collections.Counter)
    regen_checked = 0
    signs = sorted({p.split("/")[2].split(". ", 1)[1] for p, r in role.items() if r == "val"})
    for sign in signs:
        items, info = sign_sources(sign)
        refs = [i for i in items if i["usable"] and role[i["file_path"]] == "train"]
        val_items = [i for i in items if role[i["file_path"]] == "val"]
        for it in val_items:
            bpath = ROOT / "dl2_data" / "synth_v2" / Path(it["file_path"]).parent.name / f"{it['stem']}.npz"
            if not bpath.exists():
                excl["clip without synthetic bundle (not usable)"] += 1
                continue
            samples, _ = load_bundle(bpath)
            raw = load_landmarks(landmark_path(it["file_path"]))
            clean, feats, segs = process(raw)
            base = copy_clean(clean)
            for h in ("left", "right"):
                base[f"{h}_depth"] = wrist_depth(raw, clean, h)
            _, _, src_arrays = recompute(raw, base)
            src_desc = {h: hand_descriptors(src_arrays, h) for h in ("left", "right")}
            ref_desc = {h: [hand_descriptors(r["F"], h) for r in refs] for h in ("left", "right")}
            for s in samples:
                meta = s["meta"]
                kind = meta["kind"]
                if kind == "positive":
                    # correct samples: firing rate of hints (any group/hand used in the app)
                    if meta["tag"] == "none":
                        arr = src_arrays
                    else:
                        c = apply_time_warp(base, 0.75 if meta["tag"] == "timewarp0.75" else 1.33)
                        _, _, arr = recompute(raw, c)
                    for rl, hand in roles.items():
                        if rl == "nondominant" and sign not in bundle.two_handed:
                            continue
                        if not hand_quality(arr, hand, DEFAULT_CRITERIA)["usable"]:
                            continue
                        n_correct_samples[(rl, meta["tag"] == "none")] += 1
                        chk = _descriptor_checks(arr, hand, refs)["checks"]
                        for comp in ("handshape", "orientation"):
                            for name, c in emitted_hints(chk, comp):
                                on_correct[("real" if meta["tag"] == "none" else "timewarp", rl)][hint_type(name, c["direction"])] += 1
                    continue
                if kind != "single":
                    continue
                spec = meta["specs"][0]
                comp, rl = spec["component"], spec["role"]
                if comp not in ("handshape", "orientation"):
                    continue
                st = label_status(meta, spreads[sign][str(FOLD)])[f"{rl}.{comp}"]["status"]
                if st not in ("clear", "ambiguous"):
                    excl[f"label status {st}"] += 1
                    continue
                hand = roles[rl]
                c, _, _ = apply_specs(base, roles, segs, meta["specs"])
                feats_c, _, arr = recompute(raw, c)
                if regen_checked < 50:                                    # regeneration == stored sample
                    X = compute_features_v2(raw, c, feats_c, "right")["X"]
                    np.testing.assert_allclose(X, s["X"], equal_nan=True, atol=1e-4)
                    regen_checked += 1
                if not hand_quality(arr, hand, DEFAULT_CRITERIA)["usable"]:
                    excl["perturbed hand not usable"] += 1
                    continue
                dc = _descriptor_checks(arr, hand, refs)            # the existing implementation, unchanged
                checks, att_desc = dc["checks"], dc["learner"]
                hints = emitted_hints(checks, comp)
                if not hints:
                    excl[f"{st}: no hint produced"] += 1
                # TCN display condition
                out = model_outputs(bundle, s["X"], s["M"], sign)
                tgt = calibrated_targets(bundle, out)[f"{rl}.{comp}"]
                flagged = tgt.get("decision") == "error"
                et_names = {"handshape": ["curl_fingers", "curl_index", "spread_fingers", "thumb_tuck", "straighten_fingers"],
                            "orientation": ["rotate_forearm_pos", "rotate_forearm_neg", "flex_wrist"]}[comp]
                et_pred = et_names[int(np.argmax(out["error_type"][f"{rl}.{comp}"]))]
                for name, chk in hints:
                    verdict = judge(name, chk, att_desc, src_desc[hand], [d.get(name) for d in ref_desc[hand]])
                    ht = hint_type(name, chk["direction"])
                    if st == "ambiguous":
                        res["ambiguous"][ht][verdict] += 1
                        continue
                    res["all_clear"][ht][verdict] += 1
                    if flagged:
                        res["display"][ht][verdict] += 1
                        by_hand[(ht, rl)][verdict] += 1
                        key = ("orientation", None) if name in ORI_NAMES else \
                              ("flex" if name.startswith("flex_") else name, chk["direction"])
                        etype[ht]["consistent" if et_pred in ETYPE_CONSISTENT[key] else "inconsistent"] += 1

    def summarise(counter_by_type):
        out = {}
        for ht, c in sorted(counter_by_type.items()):
            n = sum(c.values())
            agree, wrong = c["correct"] / n, c["wrong"] / n
            out[ht] = {"emitted": n, "correct": c["correct"], "wrong": c["wrong"], "unverifiable": c["unverifiable"],
                       "agreement": round(agree, 3), "agreement_ci95": wilson(c["correct"], n),
                       "wrong_rate": round(wrong, 3), "wrong_ci95": wilson(c["wrong"], n)}
        return out

    display = summarise(res["display"])
    for ht, d in display.items():
        d["gate"] = ("insufficient data" if d["emitted"] < MIN_N else
                     "PASS" if d["agreement"] >= AGREE_MIN and d["wrong_rate"] <= WRONG_MAX else "fail")
    all_types = sorted(set(res["all_clear"]) | set(display))
    report = {
        "fold": FOLD, "scheme": SCHEME, "validation_session": folds["folds"][FOLD]["val_sessions"],
        "reference_sessions": folds["folds"][FOLD]["train_sessions"],
        "gates": {"agreement_min": AGREE_MIN, "wrong_max": WRONG_MAX, "min_emitted": MIN_N},
        "regenerated_samples_checked_against_stored_features": regen_checked,
        "display_condition": display,
        "all_clear_samples": summarise(res["all_clear"]),
        "ambiguous_samples_not_gated": summarise(res["ambiguous"]),
        "by_hand_display": {f"{ht} | {rl}": dict(c) for (ht, rl), c in sorted(by_hand.items())},
        "exclusions": dict(excl),
        "hints_on_correct_samples": {f"{k[0]} | {k[1]}": {"samples": n_correct_samples[(k[1], k[0] == "real")],
                                                          "hints": dict(v)} for k, v in sorted(on_correct.items())},
        "tcn_error_type_cross_check": {ht: dict(c) for ht, c in sorted(etype.items())},
        "passing_hint_types": [ht for ht, d in display.items() if d["gate"] == "PASS"],
        "hint_types_never_emitted_in_display_condition": [ht for ht in all_types if ht not in display],
    }
    out_dir = ROOT / "reports" / "hints"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "direction_hint_validation.json").write_text(json.dumps(report, indent=1))
    lines = ["# Direction-hint validation (fold 5 validation session S1; synthetic errors)", "",
             f"Gates: agreement >= {AGREE_MIN}, wrong-direction <= {WRONG_MAX}, >= {MIN_N} emitted hints "
             "(display condition = TCN flags the component). Analysis only; no hint enabled.", "",
             "| hint type | emitted | correct | wrong | unverifiable | agreement [95% CI] | wrong rate [95% CI] | gate |",
             "|---|---|---|---|---|---|---|---|"]
    for ht, d in display.items():
        lines.append(f"| {ht} | {d['emitted']} | {d['correct']} | {d['wrong']} | {d['unverifiable']} | "
                     f"{d['agreement']:.2f} {d['agreement_ci95']} | {d['wrong_rate']:.2f} {d['wrong_ci95']} | {d['gate']} |")
    lines += ["", "Unconditional (all clear samples):", "",
              "| hint type | emitted | agreement | wrong rate |", "|---|---|---|---|"]
    for ht, d in report["all_clear_samples"].items():
        lines.append(f"| {ht} | {d['emitted']} | {d['agreement']:.2f} | {d['wrong_rate']:.2f} |")
    lines += ["", f"Exclusions: {dict(excl)}", "",
              f"Hints on correct samples: {json.dumps(report['hints_on_correct_samples'])}", "",
              f"TCN error-type cross-check (secondary, not independent): {json.dumps(report['tcn_error_type_cross_check'])}"]
    (out_dir / "direction_hint_validation.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
