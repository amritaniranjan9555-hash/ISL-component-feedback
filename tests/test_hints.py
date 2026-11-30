"""Measured handshape hints: only the 9 validated types, descriptive wording,
shown only on flagged handshape cards, same computation as the Phase C validation."""

import copy
import hashlib
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from isl.feedback_policy import apply_policy  # noqa: E402
from isl.hints import (ALLOWED_HINT_TYPES, HINT_NOTE, NO_HINT_NOTE, HintReferences, handshape_hints,  # noqa: E402
                       parse_hint_type, wording)
from test_feedback_policy import analysis, by  # noqa: E402

REFS_PATH = ROOT / "configs" / "bundles" / "tcn_v3_hint_references.json"
VALIDATION = ROOT / "reports" / "hints" / "direction_hint_validation.json"
CFG = json.loads((ROOT / "configs" / "app.json").read_text())
POLICY = CFG["policy"]
DISABLED = ["flex_thumb:more bent", "palm_faces_more", "fingers_point_more", "finger_spread:closer together",
            "thumb_index_gap:closer to index", "thumb_index_gap:further from index", "flex_thumb:straighter"]
REFS = HintReferences(REFS_PATH)


def far(sign="Thank you", role="dominant", **over):
    """Learner descriptors at the reference medians, with overrides."""
    import numpy as np
    vals = REFS.values(sign, role)
    d = {k: float(np.median([x for x in v if x is not None])) for k, v in vals.items()}
    d.update(over)
    return d


def flagged(desc_dom=None, desc_nd=None, **kw):
    a = analysis(**kw)
    a["hand_descriptors"] = {"dominant": desc_dom or {}, "nondominant": desc_nd or {}}
    return a


class TestEnabledTypes(unittest.TestCase):
    def test_enabled_equals_committed_passing_types(self):
        val = json.loads(VALIDATION.read_text())
        self.assertEqual(set(REFS.enabled), set(val["passing_hint_types"]))
        self.assertEqual(set(REFS.enabled), set(ALLOWED_HINT_TYPES))
        self.assertEqual(len(REFS.enabled), 9)
        for ht in REFS.enabled:
            d = val["display_condition"][ht]
            self.assertGreaterEqual(d["agreement"], 0.80)
            self.assertLessEqual(d["wrong_rate"], 0.10)
        for ht in DISABLED:
            self.assertNotIn(ht, REFS.enabled)
            self.assertNotIn(ht, ALLOWED_HINT_TYPES)

    def test_reference_file_provenance(self):
        meta = REFS.meta
        self.assertEqual(meta["validation_report_sha256"], hashlib.sha256(VALIDATION.read_bytes()).hexdigest())
        bundle = json.loads((ROOT / "configs" / "bundles" / "tcn_v3_bundle.json").read_text())
        self.assertEqual(meta["reference_sessions"], bundle["sessions"]["train"])        # training clips only
        self.assertNotIn(bundle["sessions"]["val"][0], meta["reference_sessions"])
        self.assertNotIn(bundle["sessions"]["test"][0], meta["reference_sessions"])
        for sign, v in REFS.refs.items():
            self.assertEqual("nondominant" in v["values"], sign in bundle["two_handed_signs"], sign)

    def test_editing_the_file_cannot_enable_a_failed_type(self):
        import tempfile
        d = json.loads(REFS_PATH.read_text())
        d["enabled_hint_types"] = d["enabled_hint_types"] + DISABLED
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(d, f)
        self.assertEqual(set(HintReferences(f.name).enabled), set(ALLOWED_HINT_TYPES))

    def test_wording_is_descriptive_only(self):
        for ht in REFS.enabled:
            text = wording(*parse_hint_type(ht))
            self.assertTrue(text.startswith("In our reference recordings, "), text)
            for w in ("try", "should", "must", "correct", "wrong", "mistake", "error", "fix", "need"):
                self.assertNotIn(w, text.lower().split(), (w, text))
        self.assertEqual(wording("flex_index", "high"),
                         "In our reference recordings, the index finger was less bent than in your video.")
        self.assertEqual(wording("flex_pinky", "low"),
                         "In our reference recordings, the little finger (pinky) was more bent than in your video.")
        self.assertEqual(wording("finger_spread", "high"),
                         "In our reference recordings, the fingers were held closer together than in your video.")
        for note in (HINT_NOTE, NO_HINT_NOTE):
            for w in ("correct", "wrong", "mistake", "error"):
                self.assertNotIn(w, note.lower())
        self.assertIn("not the only acceptable", HINT_NOTE)
        self.assertIn("computer-generated", HINT_NOTE)


class TestHintComputation(unittest.TestCase):
    def test_enabled_direction_produces_hint(self):
        h = handshape_hints(far(flex_index=1000.0), "Thank you", "dominant", REFS)
        self.assertEqual([x["type"] for x in h], ["flex_index:more bent"])
        h = handshape_hints(far(flex_ring=-1000.0), "Thank you", "dominant", REFS)
        self.assertEqual([x["type"] for x in h], ["flex_ring:straighter"])

    def test_disabled_types_never_produced(self):
        d = far(flex_thumb=1000.0, thumb_index_gap=100.0, finger_spread=-1000.0)
        self.assertEqual(handshape_hints(d, "Thank you", "dominant", REFS), [])

    def test_at_most_two_strongest_first(self):
        d = far(flex_index=200.0, flex_middle=1000.0, flex_ring=500.0)
        h = handshape_hints(d, "Thank you", "dominant", REFS)
        self.assertEqual([x["type"] for x in h], ["flex_middle:more bent", "flex_ring:more bent"])

    def test_missing_measurement_gives_no_hint(self):
        self.assertEqual(handshape_hints({}, "Thank you", "dominant", REFS), [])
        self.assertEqual(handshape_hints(far(), "Thank you", "dominant", REFS), [])       # inside the range
        self.assertEqual(handshape_hints(far(flex_index=1000.0), "Hello", "nondominant", REFS), [])


class TestReadableWording(unittest.TestCase):
    def test_learner_wording_for_every_enabled_type(self):
        from isl.hints import learner_wording
        for ht in ALLOWED_HINT_TYPES:
            text, tip = learner_wording(*parse_hint_type(ht))
            self.assertTrue(text.startswith("Your"))
            self.assertTrue(tip.startswith("Try"))
            for w in ("correct", "wrong", "mistake", "error"):
                self.assertNotIn(w, (text + tip).lower())

    def test_reference_descriptions(self):
        from isl.hints import reference_handshape
        self.assertEqual(reference_handshape("Hello", "dominant", REFS), "fingers straight and held together")
        self.assertEqual(reference_handshape("Alright", "dominant", REFS), "fingers curled into the palm")
        self.assertIn("except the index finger", reference_handshape("Good Morning", "dominant", REFS))
        self.assertIsNone(reference_handshape("Hello", "nondominant", REFS))


class TestPolicyWithHints(unittest.TestCase):
    def test_flagged_handshape_gets_hints_and_note(self):
        a = flagged(far(flex_index=1000.0), decision="error")
        c = by(apply_policy(a, POLICY, REFS)["components"], "dominant", "handshape")
        self.assertEqual(c["hints"], ["Your index finger is more bent than the reference signer's."])
        self.assertEqual(c["tips"], ["Try straightening your index finger a little, like the reference signer."])
        self.assertTrue(c["reference_description"].startswith("Reference signer: fingers"))
        self.assertEqual(c["hint_types"], ["flex_index:more bent"])
        self.assertEqual(c["hint_note"], HINT_NOTE)
        self.assertEqual(c["decision"], "possible_difference")

    def test_flagged_without_reliable_hint_gets_fallback(self):
        a = flagged(far(flex_thumb=1000.0), decision="error")             # only a disabled type would fire
        c = by(apply_policy(a, POLICY, REFS)["components"], "dominant", "handshape")
        self.assertEqual((c["hints"], c["tips"], c["hint_note"]), ([], [], None))
        self.assertIn("Compare how the fingers are bent", c["message"])           # readable fallback

    def test_no_hints_unless_flagged(self):
        for dec in ("ok", "uncertain"):
            a = flagged(far(flex_index=1000.0), decision=dec)
            c = by(apply_policy(a, POLICY, REFS)["components"], "dominant", "handshape")
            self.assertEqual((c["hints"], c["hint_note"]), ([], None), dec)

    def test_no_hints_on_other_components(self):
        a = flagged(far(flex_index=1000.0), far(flex_index=1000.0), decision="error")
        for c in apply_policy(a, POLICY, REFS)["components"]:
            if c["component"] != "handshape":
                self.assertEqual((c["hints"], c["hint_types"], c["hint_note"]), ([], [], None), c["component"])

    def test_hand_policies(self):
        # non-dominant hand of a sign not analysed for that hand: not applicable, no hints
        a = flagged(far("Hello", flex_index=1000.0), {"flex_index": 1000.0}, sign="Hello", two_handed=False,
                    decision="error")
        c = by(apply_policy(a, POLICY, REFS)["components"], "nondominant", "handshape")
        self.assertEqual((c["status"], c["hints"], c["hint_note"]), ("not_applicable", [], None))
        # two-handed sign: non-dominant hints use the non-dominant references
        a = flagged(far(), far(role="nondominant", flex_middle=1000.0), decision="error")
        c = by(apply_policy(a, POLICY, REFS)["components"], "nondominant", "handshape")
        self.assertEqual(c["hint_types"], ["flex_middle:more bent"])
        # hand not visible enough: not assessable, no hints
        a = flagged(far(flex_index=1000.0), decision="error", usable=(False, True))
        c = by(apply_policy(a, POLICY, REFS)["components"], "dominant", "handshape")
        self.assertEqual((c["status"], c["hints"]), ("not_assessable", []))

    def test_hints_disabled_by_config(self):
        pol = copy.deepcopy(POLICY)
        pol["hints"]["enabled"] = False
        c = by(apply_policy(flagged(far(flex_index=1000.0), decision="error"), pol, REFS)["components"],
               "dominant", "handshape")
        self.assertEqual((c["hints"], c["hint_note"]), ([], None))

    def test_sign_gate_still_hides_components_by_default(self):
        res = apply_policy(flagged(far(flex_index=1000.0), decision="error", match_low=True), POLICY, REFS)
        self.assertEqual((res["sign_check"]["action"], res["sign_check"]["components_hidden"]), ("gate", True))
        self.assertTrue(by(res["components"], "dominant", "handshape")["hints"])     # available on opt-in only

    def test_schema_guards(self):
        from app.schemas import Component
        base = dict(component="handshape", hand="dominant", status="experimental", decision="possible_difference",
                    probability=0.9, peak_time_s=1.0, message="m", reason=None)
        Component(**base, hints=["h"], hint_types=["flex_index:more bent"], hint_note="n")
        for bad in (dict(base, component="orientation"), dict(base, decision="unclear")):
            with self.assertRaises(Exception):
                Component(**bad, hints=["h"], hint_types=["flex_index:more bent"], hint_note="n")
        with self.assertRaises(Exception):
            Component(**base, hints=["h"], hint_types=["palm_faces_more"], hint_note="n")


@unittest.skipUnless((ROOT / "landmarks/Greetings/55. Thank you/MVI_0006.npz").exists(), "data missing")
class TestSameAsValidatedImplementation(unittest.TestCase):
    def test_matches_phase_c_descriptor_checks(self):
        """For perturbed fold-5 TRAINING clips, the app's hints equal the directions the
        validated implementation (isl.assess._descriptor_checks) gives for the enabled types."""
        import numpy as np  # noqa: F401
        from isl.assess import _descriptor_checks
        from isl.descriptors import hand_descriptors
        from isl.dl2_data import sign_sources
        from isl.features_v2 import role_hands, wrist_depth
        from isl.landmarks_io import landmark_path, load_landmarks
        from isl.pipeline import process
        from isl.synthesis_v2 import apply_specs, spec
        from isl.synthetic import copy_clean, recompute
        role = json.loads((ROOT / "configs" / "folds_loso6.json").read_text())["folds"][5]["role"]
        items, _ = sign_sources("Thank you")
        refs = [i for i in items if i["usable"] and role[i["file_path"]] == "train"]
        clip = "preprocessed/Greetings/55. Thank you/MVI_0006.mp4"
        self.assertEqual(role[clip], "train")
        raw = load_landmarks(landmark_path(clip))
        clean, feats, segs = process(raw)
        base = copy_clean(clean)
        for h in ("left", "right"):
            base[f"{h}_depth"] = wrist_depth(raw, clean, h)
        roles = role_hands("right")
        checked = 0
        for sp in (spec("handshape", "curl_fingers", 3, "dominant"), spec("handshape", "straighten_fingers", 3, "dominant"),
                   spec("handshape", "spread_fingers", 3, "dominant"), spec("handshape", "curl_index", 2, "nondominant")):
            c, _, _ = apply_specs(base, roles, segs, [sp])
            _, _, arr = recompute(raw, c)
            hand = roles[sp["role"]]
            mine = {h["type"] for h in handshape_hints(hand_descriptors(arr, hand), "Thank you", sp["role"], REFS,
                                                       max_hints=99)}
            checks = _descriptor_checks(arr, hand, refs)["checks"]
            theirs = set()
            for ht in REFS.enabled:
                name, want = parse_hint_type(ht)
                if checks[name]["direction"] == want:
                    theirs.add(ht)
            self.assertEqual(mine, theirs, sp)
            checked += len(mine)
        self.assertGreater(checked, 0)


if __name__ == "__main__":
    unittest.main()
