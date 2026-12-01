"""
Natural-language, component-specific feedback from an assessment
(isl.assess.assess). Rules (all deterministic, see FEEDBACK_PROTOTYPE_REPORT.md):

* Only components with status "assessed" get feedback. "unreliable" and
  "unavailable" components get a neutral "not assessed" line with the reason,
  never advice.
* Main message depends only on the component's band:
      close   -> "... is close to the references."
      within  -> "... is similar to the references, with small differences."
      outside -> component-specific "differs" / "may need adjustment" message.
* Hints (max 2 per component) are added only when the band is NOT "close" AND
  an interpretable descriptor of that component lies outside the references'
  Tukey fences (isl.scoring.descriptor_check). Hints are ordered by how far
  beyond the fence they are. Orientation wording is hedged because depth from
  one camera is unreliable.
* No overall right/wrong verdict is produced.
"""

from .descriptors import describe_direction

LABELS = {"handshape": "handshape", "location": "hand location",
          "movement": "movement", "orientation": "palm orientation"}
ORDER = ("handshape", "location", "movement", "orientation")
POINT_NAMES = {"forehead_est": "forehead", "nose": "nose", "mouth": "mouth",
               "chin_est": "chin", "chest_est": "chest"}
OUTSIDE_MESSAGES = {
    "handshape": "Your handshape differs from the reference handshape.",
    "location": "Your hand location differs from the references.",
    "movement": "Your movement differs from the references.",
    "orientation": "Your palm orientation may need adjustment.",
}
MAX_HINTS = 2


def _hint(name, direction, check, key_point, hand):
    up = direction == "high"
    if name.startswith("hold_dist_"):
        point = name[len("hold_dist_"):]
        if point != key_point:
            return None
        p = POINT_NAMES[point]
        return (f"Try bringing your hand closer to your {p}." if up else
                f"Your hand comes closer to your {p} than in the references; keep it slightly further away.")
    if name == "hold_y":
        return ("Your hand is held higher than in the references; try lowering it slightly." if up else
                "Your hand is held lower than in the references; try raising it slightly.")
    if name == "hold_x":
        return ("Your hand is further to your left than in the references; move it slightly to your right."
                if up else
                "Your hand is further to your right than in the references; move it slightly to your left.")
    if name == "path_length":
        return ("Your movement is larger than in the references; try a smaller, more controlled movement."
                if up else "Your movement is smaller than in the references; try making it more pronounced.")
    if name == "extent_y":
        return ("Your hand travels further up and down than in the references." if up else
                "Your hand travels less up and down than in the references.")
    if name == "extent_x":
        return ("Your hand travels further sideways than in the references." if up else
                "Your hand travels less sideways than in the references.")
    if name == "active_duration_s":
        return ("You signed more slowly than the reference signers." if up else
                "You signed faster than the reference signers.")
    if name.startswith("flex_"):
        f = name[5:]
        part = "thumb" if f == "thumb" else f"{f} finger"
        return (f"Your {part} is more bent than in the references; try straightening it a little." if up else
                f"Your {part} is straighter than in the references; try bending it slightly.")
    if name == "finger_spread":
        return ("Your fingers are more spread apart than in the references; try keeping them closer together."
                if up else "Your fingers are closer together than in the references; try spreading them slightly.")
    if name == "thumb_index_gap":
        return ("Your thumb is held further from your index finger than in the references." if up else
                "Your thumb is held closer to your index finger than in the references.")
    if name == "normal_angle_deg" and up:
        ref = describe_direction(check.get("reference_mean_vector"), hand)
        you = describe_direction(check.get("learner_vector"), hand)
        return f"In the references the palm mostly faces {ref}; in your attempt it faces more {you}."
    if name == "finger_angle_deg" and up:
        ref = describe_direction(check.get("reference_mean_vector"), hand)
        you = describe_direction(check.get("learner_vector"), hand)
        return f"In the references the fingers mostly point {ref}; yours point more {you}."
    return None


def component_feedback(component, score, checks, key_point, hand):
    label = LABELS[component]
    out = {"component": component, "status": score["status"], "band": score.get("band"),
           "message": None, "hints": [], "not_assessed": None}
    if score["status"] != "assessed":
        out["not_assessed"] = f"{label.capitalize()} was not assessed: {score.get('reason') or score['status']}."
        return out
    band = score["band"]
    if band == "close":
        out["message"] = f"Your {label} is close to the references."
        return out
    out["message"] = (OUTSIDE_MESSAGES[component] if band == "outside" else
                      f"Your {label} is similar to the references, with small differences.")
    cands = [(c["severity"], n, c) for n, c in checks.items()
             if c["group"] == component and c.get("direction")]
    cands.sort(key=lambda x: -x[0])
    for _, name, chk in cands:
        h = _hint(name, chk["direction"], chk, key_point, hand)
        if h and h not in out["hints"]:
            out["hints"].append(h)
        if len(out["hints"]) >= MAX_HINTS:
            break
    if band == "outside" and not out["hints"]:
        out["hints"].append("No single specific difference was identified; compare your attempt "
                            "with a reference video.")
    return out


def build_feedback(result):
    fb = {"hands": {}, "capture_notes": [n["note"] for n in result["capture_notes"]]}
    for hand, h in result["hands"].items():
        checks = h["descriptors"]["checks"]
        key = h["descriptors"]["key_location_point"]
        fb["hands"][hand] = {
            "role": h["role"],
            "components": [component_feedback(c, h["components"][c], checks, key, hand) for c in ORDER]}
    return fb


def render_text(result, fb):
    L = [f"Sign: {result['sign']}    Input: {result['input']}",
         f"Reference bank: {result['bank']}"]
    for hand, h in result["hands"].items():
        n = h["n_usable_references"]
        L += ["", f"--- {hand.upper()} hand ({h['role']}), compared with {n} reference recordings"
              + (" (this recording itself excluded)" if h["self_excluded"] else "") + " ---",
              f"{'component':12s} {'status':11s} {'band':8s} {'distance':>9s} {'typical':>8s} "
              f"{'fence':>8s} {'ref pct':>7s}  unit"]
        for c in ORDER:
            s = h["components"][c]

            def f(x, nd=3):
                return "-" if x is None else f"{x:.{nd}f}"
            pct = f(s["reference_percentile"], 0)
            band = s["band"] or "-"
            L.append(f"{c:12s} {s['status']:11s} {band:8s} {f(s['distance']):>9s} "
                     f"{f(s['typical']):>8s} {f(s['upper_fence']):>8s} {pct:>7s}  {s['unit']}")
        L.append("")
        L.append("Feedback:")
        for item in fb["hands"][hand]["components"]:
            if item["message"]:
                L.append(f"  * {item['message']}")
                for hint in item["hints"]:
                    L.append(f"      - {hint}")
            else:
                L.append(f"  * ({item['not_assessed']})")
    if fb["capture_notes"]:
        L += ["", "Recording notes:"] + [f"  ! {n}" for n in fb["capture_notes"]]
    L += ["", "How to read this: 'distance' is the median DTW distance to the references "
          "(lower = closer). 'typical' is the median of the same statistic for the reference "
          "recordings themselves; 'fence' is the upper end of their normal spread (Q3 + 1.5 IQR). "
          "Band: close <= typical < within <= fence < outside. 'ref pct' = % of reference recordings "
          "that are at least as far from the other references. These are NOT accuracy or confidence "
          "percentages, and the cut-offs are provisional (about 19 references, signers unknown)."]
    return "\n".join(L)
