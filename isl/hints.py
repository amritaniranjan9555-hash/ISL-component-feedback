"""
Measured, descriptive handshape hints (enabled 2026-11-21 by team decision).

Only hint types that PASSED both gates of the Phase C validation
(docs/FEEDBACK_HINTS_VALIDATION.md; agreement >= 0.80, wrong-direction <= 0.10)
can ever be produced. The list comes from the exported reference file
(configs/bundles/tcn_v3_hint_references.json, built from the committed
validation report) and is intersected with ALLOWED_HINT_TYPES below, so a
failed type cannot be switched on by editing a file.

A hint is computed EXACTLY as in the validation: isl.descriptors.
hand_descriptors(learner) vs the reference values with isl.scoring.
descriptor_check (Tukey fences). It is shown only for a handshape card the TCN
flags as "possible difference" (isl/feedback_policy.py). Wording describes the
reference recordings; it never instructs the learner and never calls the
reference the only acceptable form.
"""

import json
from pathlib import Path

from .scoring import descriptor_check

# the 9 types that passed Phase C (d066e8e); a hard upper bound
ALLOWED_HINT_TYPES = frozenset({
    "flex_index:more bent", "flex_index:straighter",
    "flex_middle:more bent", "flex_middle:straighter",
    "flex_ring:more bent", "flex_ring:straighter",
    "flex_pinky:more bent", "flex_pinky:straighter",
    "finger_spread:more spread",
})
FINGER_WORDS = {"index": "index finger", "middle": "middle finger", "ring": "ring finger",
                "pinky": "little finger (pinky)"}
DIRECTIONS = {"more bent": "high", "straighter": "low", "more spread": "high"}
HINT_NOTE = ("Measured comparison with our reference recordings. Experimental: checked only on "
             "computer-generated examples, not on real learners. Signers differ, and the reference "
             "recordings are not the only acceptable way to form the sign.")
NO_HINT_NOTE = "No specific, reliable description is available for this possible difference."
MAX_HINTS = 2


# Learner-facing wording (feedback redesign 2026-11-22, user request for readable feedback):
# the SAME validated hint types, phrased about the learner's video plus a gentle tip.
LEARNER_TEXT = {"high": "Your {finger} is more bent than the reference signer's.",
                "low": "Your {finger} is straighter than the reference signer's."}
LEARNER_TIP = {"high": "Try straightening your {finger} a little, like the reference signer.",
               "low": "Try bending your {finger} a little more, like the reference signer."}
SPREAD_TEXT = "Your fingers are spread wider apart than the reference signer's."
SPREAD_TIP = "Try holding your fingers a little closer together, like the reference signer."


def learner_wording(name, direction):
    """(sentence about the learner's video, tip) for a validated hint type."""
    if name.startswith("flex_"):
        finger = FINGER_WORDS[name[5:]]
        return LEARNER_TEXT[direction].format(finger=finger), LEARNER_TIP[direction].format(finger=finger)
    if name == "finger_spread" and direction == "high":
        return SPREAD_TEXT, SPREAD_TIP
    raise ValueError(f"no wording for {name} {direction}")


# Plain description of the REFERENCE signers' handshape (median over the reference clips).
# Bins chosen from the per-sign reference medians and checked against reference video frames of
# Hello, Thank you, Alright, Good Morning, How are you and Pleased (docs/APP_ARCHITECTURE.md).
# Only finger bend and spread are described: these are the validated descriptors; palm direction,
# thumb and hand height did not match the videos reliably and are not described.
BEND_WORDS = ((95.0, "straight"), (135.0, "slightly bent"), (float("inf"), "curled into the palm"))
SPREAD_WORDS = ((38.0, "held together"), (55.0, "slightly apart"), (float("inf"), "spread apart"))
FINGER_ORDER = ("index", "middle", "ring", "pinky")
OUTLIER_DEG = 25.0


def _bin(value, bins):
    for limit, word in bins:
        if value < limit:
            return word
    return bins[-1][1]


def describe_handshape(flex, spread=None):
    """Plain words for one hand. flex: {finger: summed flexion (deg)} for
    index/middle/ring/pinky; spread: summed finger spread (deg) or None.
    The hand is described by the MEAN bend of the four fingers; a finger is
    named separately only if it differs from that mean by more than
    OUTLIER_DEG and falls in another word bin (avoids flip-flopping wording
    near a bin edge)."""
    import numpy as np
    if not flex or not all(f in flex and flex[f] is not None and np.isfinite(flex[f]) for f in FINGER_ORDER):
        return None
    mean = float(np.mean([flex[f] for f in FINGER_ORDER]))
    main = _bin(mean, BEND_WORDS)
    odd = [f for f in FINGER_ORDER if abs(flex[f] - mean) > OUTLIER_DEG and _bin(flex[f], BEND_WORDS) != main]
    text = f"fingers {main}"
    if main != "curled into the palm" and spread is not None and np.isfinite(spread):
        text += " and " + _bin(float(spread), SPREAD_WORDS)
    if odd:
        names = " and ".join(FINGER_WORDS[f].split(" (")[0] for f in odd)
        verb = "is" if len(odd) == 1 else "are"
        text += f", except the {names}, which {verb} {_bin(flex[odd[0]], BEND_WORDS)}"
    return text


def reference_handshape(sign, role, hint_refs):
    """The reference signers' handshape in words (medians over the reference clips)."""
    import numpy as np
    ref = hint_refs.values(sign, role) if hint_refs else None
    if not ref or not all(f"flex_{f}" in ref for f in FINGER_ORDER):
        return None
    flex = {f: float(np.median(ref[f"flex_{f}"])) for f in FINGER_ORDER}
    spread = float(np.median(ref["finger_spread"])) if "finger_spread" in ref else None
    return describe_handshape(flex, spread)


def learner_handshape(desc):
    """The learner's handshape in the same words, from isl.descriptors.hand_descriptors."""
    if not desc:
        return None
    return describe_handshape({f: desc.get(f"flex_{f}") for f in FINGER_ORDER}, desc.get("finger_spread"))


def parse_hint_type(ht):
    """'flex_index:more bent' -> ('flex_index', 'high')."""
    name, word = ht.split(":", 1)
    return name, DIRECTIONS[word]


def wording(name, direction):
    """Descriptive sentence about the reference recordings (learner more bent
    -> the references were less bent, and so on)."""
    if name.startswith("flex_"):
        finger = FINGER_WORDS[name[5:]]
        return (f"In our reference recordings, the {finger} was less bent than in your video." if direction == "high"
                else f"In our reference recordings, the {finger} was more bent than in your video.")
    if name == "finger_spread" and direction == "high":
        return "In our reference recordings, the fingers were held closer together than in your video."
    raise ValueError(f"no wording for {name} {direction}")


class HintReferences:
    def __init__(self, path):
        d = json.loads(Path(path).read_text())
        self.meta = {k: v for k, v in d.items() if k != "references"}
        self.enabled = sorted(set(d["enabled_hint_types"]) & ALLOWED_HINT_TYPES)
        self.refs = d["references"]

    def values(self, sign, role):
        return self.refs.get(sign, {}).get("values", {}).get(role)


def handshape_hints(learner_desc, sign, role, hint_refs, max_hints=MAX_HINTS):
    """Enabled hints for one hand: list of {"type", "text", "severity"},
    strongest first (at most max_hints). Empty if nothing reliable applies."""
    ref = hint_refs.values(sign, role) if hint_refs else None
    if not ref or not learner_desc:
        return []
    found = []
    for ht in hint_refs.enabled:
        name, want = parse_hint_type(ht)
        if name not in ref:
            continue
        direction, severity = descriptor_check(learner_desc.get(name), ref[name])
        if direction == want:
            text, tip = learner_wording(name, want)
            found.append({"type": ht, "text": text, "tip": tip, "severity": round(float(severity), 3)})
    found.sort(key=lambda h: -h["severity"])
    return found[:max_hints]
