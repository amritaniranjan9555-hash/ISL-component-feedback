"""
Display policy for the prototype: turns MODEL OUTPUTS (isl.model.infer.
analyze_landmarks) into what a learner may see. Team decisions (2026-11-21):

  * handshape and orientation: shown as EXPERIMENTAL analysis only;
  * location and movement: always "not_assessable" -- the model's numbers for
    them are dropped here, on the server, whatever they are;
  * the non-dominant hand of a sign whose reference recordings show that hand
    INACTIVE (measured on our dataset, not a linguistic classification):
    "not_applicable" -- the model was never trained on non-dominant-hand
    deviations for such signs;
  * a hand that fails the quality check: "not_assessable" for that hand;
  * a low sign-match score: policy "gate" (default): component results are
    marked hidden-by-default because they compare the video against the
    SELECTED sign and may be meaningless; the learner can still choose to see
    them (never a permanent rejection). "warn" keeps them visible;
  * measured descriptive hints ONLY for handshape cards flagged "possible
    difference", ONLY the hint types that passed the Phase C validation
    (isl/hints.py); a flagged card without such a hint gets a fallback note;
    no error-type hints, no orientation/thumb/location/movement hints;
  * wording never says correct / wrong / error; it says "possible difference".

The policy is read from configs/app.json ("policy").
"""

from .features_v2 import COMPONENTS, ROLES
from .hints import HINT_NOTE, handshape_hints, reference_handshape

DECISION_WORDS = {"error": "possible_difference", "uncertain": "unclear", "ok": "no_difference_detected"}
HAND_WORDS = {"dominant": "dominant hand", "nondominant": "non-dominant hand"}
FORBIDDEN_WORDS = ("correct", "incorrect", "wrong", "mistake", "error")       # checked by tests
NOT_TRAINED_NONDOMINANT = ("In our reference recordings of this sign the non-dominant hand stayed inactive, "
                           "so the model was not trained to assess differences in that hand for this sign. "
                           "It is not analysed here.")


COMP_WORDS = {"handshape": "handshape", "orientation": "palm orientation", "location": "hand location",
              "movement": "movement"}


YOUR_HAND = {"dominant": "your hand", "nondominant": "your other hand"}


MOMENT_WORDS = ("near the start of the sign", "in the middle of the sign", "towards the end of the sign")


def moment_phrase(peak_frame, active_range):
    """Where the flagged frame lies in the learner's own signing window, in
    words (thirds of the dominant hand's active range). Only a presentation of
    the existing peak frame; the exact time stays in peak_time_s. None when the
    frame is outside the window or no window is known."""
    if peak_frame is None or not active_range:
        return None
    a, b = active_range
    if not (a <= peak_frame <= b) or b <= a:
        return None
    pos = (peak_frame - a) / (b - a)
    return MOMENT_WORDS[0] if pos < 1 / 3 else MOMENT_WORDS[1] if pos < 2 / 3 else MOMENT_WORDS[2]


def _message(decision, comp, role, peak_s, weak=False, moment=None):
    """Plain-language card text (readable feedback, 2026-11-22; moment words
    2026-11-27). Never says correct / wrong / error; describes what to compare
    with the reference."""
    hand = YOUR_HAND[role]
    when = (moment[0].upper() + moment[1:] + ", " if moment
            else f"Around {peak_s:.1f} s, " if peak_s is not None else "")
    if comp == "handshape":
        if decision == "possible_difference":
            return (f"{when}the shape of {hand} looks different from the reference signer's. "
                    "Compare how the fingers are bent and spread at that moment.")
        if weak:
            return (f"The shape of {hand} looks close to the reference signer's; the model found only a small "
                    "difference. Compare the two videos if you are unsure.")
        if decision == "unclear":
            return f"We could not tell clearly whether the shape of {hand} differs. Compare the two videos if unsure."
        return f"The shape of {hand} looks like the reference signer's."
    if comp == "orientation":
        if decision == "possible_difference":
            return (f"{when}the palm of {hand} seems to face a different way from the reference signer's. "
                    "Compare which way the palm and fingers point at that moment.")
        if weak:
            return (f"The palm direction of {hand} looks close to the reference signer's; the model found only a "
                    "small difference. Compare the two videos if you are unsure.")
        if decision == "unclear":
            return f"We could not tell clearly whether the palm direction of {hand} differs."
        return f"The palm direction of {hand} looks like the reference signer's."
    return None


def _attach_hints(entry, analysis, role, policy, hint_refs):
    cfg = policy.get("hints", {})
    if not cfg.get("enabled") or hint_refs is None:
        return
    if entry["component"] != "handshape" or entry["decision"] != "possible_difference":
        return
    hs = handshape_hints(analysis.get("hand_descriptors", {}).get(role), analysis["sign"], role, hint_refs,
                         max_hints=cfg.get("max_per_component", 2))
    entry["hints"] = [h["text"] for h in hs]
    entry["hint_types"] = [h["type"] for h in hs]
    entry["tips"] = [h["tip"] for h in hs] if cfg.get("tips", True) else []
    entry["hint_note"] = HINT_NOTE if hs else None


def _reference_time(analysis, frame):
    """Time in the reference clip DTW-aligned to attempt `frame` (None without alignment)."""
    a = analysis.get("alignment_to_template")
    if not a or frame is None or not (0 <= frame < len(a)):
        return None
    return round(a[frame] / analysis.get("reference_fps", 15.0), 2)


def component_results(analysis, policy, hint_refs=None):
    """One entry per hand role x component, in a fixed order."""
    fps = analysis["fps"]
    out = []
    for role in ROLES:
        q = analysis["hand_quality"][role]
        for comp in COMPONENTS:
            target = f"{role}.{comp}"
            rule = policy["components"][comp]
            entry = {"component": comp, "hand": role, "status": None, "decision": None, "probability": None,
                     "peak_time_s": None, "reference_time_s": None, "moment": None, "tips": [], "reference_description": None, "message": None, "reason": None, "checks": rule.get("checks"),
                     "hints": [], "hint_types": [], "hint_note": None}
            if rule["display"] == "not_assessable":
                entry.update(status="not_assessable", reason=rule["reason"])
            elif role == "nondominant" and not analysis["two_handed_sign"]:
                entry.update(status="not_applicable", reason=NOT_TRAINED_NONDOMINANT)
            elif not q["usable"]:
                entry.update(status="not_assessable",
                             reason="This hand was not visible clearly enough: " + "; ".join(q["reasons"]) + ".")
            else:
                t = analysis["targets"][target]
                if not t["calibrated"] or t["decision"] is None:
                    entry.update(status="not_assessable", reason="No calibrated analysis is available for this part.")
                else:
                    word = DECISION_WORDS[t["decision"]]
                    weak = (word == "possible_difference"
                            and t["probability"] < policy.get("min_probability_to_flag", 0.0))
                    if weak:                                   # flag above threshold but model < 50% sure
                        word = "unclear"
                    peak = t["peak_frame"] / fps if word == "possible_difference" else None
                    moment = (moment_phrase(t["peak_frame"], analysis.get("active_range_frames"))
                              if peak is not None else None)
                    entry.update(status="experimental", decision=word, probability=round(t["probability"], 3),
                                 peak_time_s=None if peak is None else round(peak, 2),
                                 reference_time_s=_reference_time(analysis, t["peak_frame"]) if peak is not None
                                 else None, moment=moment,
                                 message=_message(word, comp, role, peak, weak, moment))
                    _attach_hints(entry, analysis, role, policy, hint_refs)
                    if comp == "handshape" and hint_refs is not None:
                        d = reference_handshape(analysis["sign"], role, hint_refs)
                        entry["reference_description"] = f"Reference signer: {d}." if d else None
            out.append(entry)
    return out


def sign_check_result(analysis, policy):
    sc = analysis["sign_check"]
    low = sc["below_threshold"]
    action = policy["low_sign_match"] if low else None
    if not low:
        message = None
    elif action == "gate":
        message = (f"The model is not confident that this video shows the sign '{analysis['sign']}'. "
                   "You may have selected a different sign, or the signing may not be clearly visible. "
                   "The component results compare your video with the selected sign, so they may be "
                   "meaningless here and are hidden by default.")
    else:
        message = f"This video may not show the sign '{analysis['sign']}'. The results below may be less reliable."
    return {"status": "uncertain_match" if low else "consistent", "probability": round(sc["probability"], 3),
            "message": message, "action": action, "components_hidden": action == "gate"}


def recognition_result(analysis, sign_check):
    """Which of the supported signs the attempt looks most like (infer.recognise:
    argmax of the sign-match logit over all signs). Presentation of an existing
    readout; it does not change the sign-check gate, which stays on the chosen sign.
    status: 'agrees' (best match = chosen sign and the sign check is confident),
    'agrees_unsure' (best match = chosen sign, sign check below threshold),
    'other_sign' (another sign matches better)."""
    rec = analysis.get("recognition")
    if not rec:
        return None
    chosen, top = analysis["sign"], rec["top"]
    if top != chosen:
        status = "other_sign"
        message = f"Your video looks most like '{top}', not '{chosen}'."
    elif sign_check["status"] == "consistent":
        status, message = "agrees", f"Recognised as '{top}' (best match among the {len(rec['ranking'])} signs)."
    else:
        status = "agrees_unsure"
        message = f"'{top}' is the closest of the {len(rec['ranking'])} signs, but the model is not confident."
    return {"top_sign": top, "chosen_sign": chosen, "status": status, "message": message,
            "ranking": [r["sign"] for r in rec["ranking"]],
            "method": "Your video is compared with each supported sign; the sign the model's sign-match "
                      "score rates highest is shown (9-way test: 33 of 38 unseen clips recognised; "
                      "docs/BASELINE_B_OPENHANDS.md)."}


HEIGHT_HAND = {"dominant": "your hand", "nondominant": "your other hand"}


def hand_height_result(analysis, policy, height_refs=None):
    """Rule-based hand-height check (isl/hand_height.py), not the model. Per hand used by the
    sign: 'higher' when the hand's highest point is above the highest reference recording of
    the sign by more than the margin; only measured for a hand that passed the quality check."""
    cfg = policy.get("hand_height") or {}
    peaks = analysis.get("hand_peaks")
    if not cfg.get("enabled") or height_refs is None or not peaks:
        return []
    from .hand_height import check
    roles = analysis.get("roles") or {"dominant": "right", "nondominant": "left"}
    used = [r for r in ROLES if r == "dominant" or analysis["two_handed_sign"]]
    out = []
    for e in check(peaks, analysis["sign"], roles, height_refs, used):
        role = e["hand"]
        if not analysis["hand_quality"][role]["usable"]:
            e["status"] = "not_measured"
        frame = peaks.get(roles[role] + "_frame") if e["status"] == "higher" else None
        fps = analysis["fps"]
        e.update(peak_time_s=None if frame is None else round(frame / fps, 2),
                 reference_time_s=_reference_time(analysis, frame),
                 moment=moment_phrase(frame, analysis.get("active_range_frames")))
        if e["status"] == "higher":
            e["message"] = (f"{HEIGHT_HAND[role][0].upper() + HEIGHT_HAND[role][1:]} goes higher than in any of our "
                            f"reference recordings of '{analysis['sign']}' (towards your face).")
            e["tip"] = "Try keeping the hand lower, at the height the reference signer uses (use 'Show this moment')."
        elif e["status"] == "ok":
            e["message"] = "The height of " + HEIGHT_HAND[role] + " is within the range of the reference signers."
            e["tip"] = None
        else:
            e["message"] = "The height of " + HEIGHT_HAND[role] + " could not be measured in this video."
            e["tip"] = None
        out.append(e)
    return out


def speed_result(analysis, policy):
    """DTW tempo check (isl/tempo.py): the attempt's signing window vs the
    reference template's, after DTW alignment. Outside the range checked in the
    speed experiments (docs/HYBRID_DTW_TCN.md section 6) the component results
    are hidden by default and the learner is asked to sign at a usual pace."""
    t = analysis.get("tempo") or {}
    cfg = policy.get("speed") or {}
    from .tempo import TEMPO_RANGE, tempo_status
    r = t.get("ratio")
    status = tempo_status(r, tuple(cfg.get("range", TEMPO_RANGE)))
    fps = analysis["fps"]
    att_s = None if not t.get("attempt_frames") else (t["attempt_frames"][1] - t["attempt_frames"][0] + 1) / fps
    ref_s = None if not t.get("reference_frames") else t["reference_frames"] / 15.0
    message = None
    if status in ("too_fast", "too_slow") and att_s and ref_s:
        word, factor = ("faster", 1 / r) if status == "too_fast" else ("more slowly", r)
        message = (f"You signed {word} than the reference signer (about {factor:.1f}x: your signing took "
                   f"{att_s:.1f} s, the reference about {ref_s:.1f} s). ")
        message += ("At this speed the camera captures too few frames of the hand to check it reliably. "
                    if status == "too_fast" else
                    "At this speed the model's results are less reliable. ")
        message += "Please sign at a normal pace and try again."
    hidden = message is not None and cfg.get("action") == "gate"
    return {"status": status, "ratio": None if r is None else round(r, 2),
            "range": list(cfg.get("range", TEMPO_RANGE)),
            "attempt_s": None if att_s is None else round(att_s, 2),
            "reference_s": None if ref_s is None else round(ref_s, 2),
            "message": message, "components_hidden": hidden}


def _join(words):
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def summary(analysis, comps, sign_check, speed, recognition=None, heights=()):
    """Plain-language overview shown first, as one of three levels:
    3 = not this sign (sign check failed or another sign matches better; feedback hidden by default),
    2 = this sign, but something looks different (a flagged part, hand height or pace),
    1 = recognised as this sign, nothing flagged."""
    s = analysis["sign"]
    other = recognition["top_sign"] if recognition and recognition["status"] == "other_sign" else None
    if sign_check["components_hidden"]:
        if other:
            return {"kind": "check_sign", "level": 3, "headline": f"This is not the '{s}' sign. It looks more like '{other}'.",
                    "lines": ["Check that you chose the sign you recorded, or record it again."]}
        return {"kind": "check_sign", "level": 3, "headline": f"This does not look like the '{s}' sign.",
                "lines": ["Check that you chose the sign you recorded, or record it again with your hands clearly in view."]}
    shown = [c for c in comps if c["status"] == "experimental"]
    flagged = [c for c in shown if c["decision"] == "possible_difference"]
    high = [h for h in heights if h["status"] == "higher"]
    lines = []
    if speed["components_hidden"]:
        word = "fast" if speed["status"] == "too_fast" else "slowly"
        return {"kind": "check_speed", "level": 2,
                "headline": f"This looks like '{s}', but you signed quite {word}.",
                "lines": ["Please sign at a normal pace and upload again so the hand can be checked reliably."]}
    parts = []
    if high:
        parts.append("hand height" + (" (both hands)" if len(high) == 2 else
                                      " (non-dominant hand)" if high[0]["hand"] == "nondominant" else ""))
    parts += [f"{COMP_WORDS[c['component']]}"
              + (f" ({HAND_WORDS[c['hand']]})" if c["hand"] == "nondominant" else "")
              + (f" {c['moment']}" if c.get("moment") else
                 f" around {c['peak_time_s']:.1f} s" if c["peak_time_s"] is not None else "") for c in flagged]
    if parts:
        headline = f"This looks like '{s}', but some parts look different. Have a closer look at: {_join(parts)}."
        lines.append("Please see the feedback below, and compare that moment with the reference signer ('Show this moment').")
    elif shown:
        headline = f"Recognised as '{s}'. No clear differences found in the parts we check."
    else:
        headline = f"Recognised as '{s}'. The hands could not be checked in this video."
    checked = sorted({COMP_WORDS[c["component"]] for c in shown}, key=list(COMP_WORDS.values()).index)
    if any(h["status"] != "not_measured" for h in heights):
        checked.append("hand height")
    if checked:
        lines.append(f"Checked: {_join(checked)}.")
    lines.append("Not checked yet: movement, and hand position other than height.")
    return {"kind": "flagged" if parts else "clear", "level": 2 if parts else 1, "headline": headline, "lines": lines}


def apply_policy(analysis, policy, hint_refs=None, height_refs=None):
    """Model analysis -> learner-facing result fields (no raw model numbers
    for components that are not shown). hint_refs: isl.hints.HintReferences."""
    comps = component_results(analysis, policy, hint_refs)
    sign = sign_check_result(analysis, policy)
    rec = recognition_result(analysis, sign)
    if rec and rec["status"] == "other_sign" and not sign["components_hidden"]:
        # another supported sign matches better: treated like a failed sign check (level 3)
        action = policy["low_sign_match"]
        sign.update(status="uncertain_match", action=action, components_hidden=action == "gate",
                    message=(f"Your video looks more like '{rec['top_sign']}' than '{analysis['sign']}'. "
                             "The component results compare your video with the selected sign, so they may be "
                             "meaningless here" + (" and are hidden by default." if action == "gate" else ".")))
    speed = speed_result(analysis, policy)
    heights = hand_height_result(analysis, policy, height_refs)
    warnings = [sign["message"]] if sign["message"] else []
    if speed["message"]:
        warnings.append(speed["message"])
    for role in ROLES:
        q = analysis["hand_quality"][role]
        if role == "dominant" or analysis["two_handed_sign"]:
            if not q["usable"]:
                warnings.append(f"The {HAND_WORDS[role]} was not visible clearly enough to analyse.")
    return {"summary": summary(analysis, comps, sign, speed, rec, heights), "recognition": rec,
            "hand_height": heights,
            "components": comps, "sign_check": sign, "speed": speed, "warnings": warnings,
            "disclaimer": policy["disclaimer"], "limitations": list(policy["limitations"])}
