"""Error synthesis v2 (isl/synthesis_v2.py) on one real two-handed clip."""

import random
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from isl.cleaning import to_body  # noqa: E402
from isl.dl2_data import effect_ratios, normalise_effects, raw_effects  # noqa: E402
from isl.features_v2 import MASK_NAMES_V2, group_slices, role_hands, wrist_depth  # noqa: E402
from isl.synthesis_v2 import (TARGETS, apply_specs, generate_for_clip, spec, to_bundle,  # noqa: E402
                              variant_list)
from isl.synthetic import copy_clean, movement_segment, palm_speed  # noqa: E402

LM = ROOT / "landmarks/Greetings/55. Thank you/MVI_9986.npz"


@unittest.skipUnless(LM.exists(), "landmarks not available")
class TestSynthesisV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from isl.landmarks_io import load_landmarks
        from isl.pipeline import process
        cls.raw = load_landmarks(LM)
        cls.clean, cls.feats, cls.segs = process(cls.raw)
        cls.roles = role_hands("right")
        cls.base = copy_clean(cls.clean)
        for h in ("left", "right"):
            cls.base[f"{h}_depth"] = wrist_depth(cls.raw, cls.clean, h)
        cls.samples = generate_for_clip(cls.raw, cls.clean, cls.feats, cls.segs, "right", True, random.Random(0))
        cls.by_tag = {s["tag"]: s for s in cls.samples}

    def changed_groups(self, s):
        ref = self.by_tag["none"]
        diff = np.nan_to_num(np.abs(s["X"] - ref["X"]))
        return {MASK_NAMES_V2[g] for g, sl in group_slices() if diff[:, sl].max() > 1e-4}

    def test_all_variants_generated(self):
        self.assertEqual(len(self.samples), len(variant_list(True, random.Random(0))))
        self.assertTrue(all(s["status"] == "ok" for s in self.samples),
                        [s["status"] for s in self.samples if s["status"] != "ok"])

    def test_labels_and_severity_follow_specs(self):
        for s in self.samples:
            want = {f"{sp['role']}.{sp['component']}": sp["severity"] for sp in s["specs"]}
            for i, t in enumerate(TARGETS):
                self.assertEqual(s["labels"][i], int(t in want), (s["tag"], t))
                self.assertEqual(s["severity"][i], want.get(t, 0), (s["tag"], t))
            if s["kind"] == "positive":
                self.assertFalse(s["modified"].any())

    def test_handshape_and_orientation_isolated_per_hand(self):
        for s in self.samples:
            if s["kind"] != "single" or s["specs"][0]["component"] not in ("handshape", "orientation"):
                continue
            target = f"{s['specs'][0]['role']}.{s['specs'][0]['component']}"
            self.assertEqual(self.changed_groups(s), {target}, s["tag"])

    def test_location_shift_leaves_other_hand_shape_and_orientation(self):
        for role in ("dominant", "nondominant"):
            s = self.by_tag[f"{role}.location.shift_down.s3"]
            other = "nondominant" if role == "dominant" else "dominant"
            ch = self.changed_groups(s)
            self.assertIn(f"{role}.location", ch)
            self.assertFalse({f"{role}.handshape", f"{role}.orientation"} & ch)
            self.assertFalse({g for g in ch if g.startswith(other)})

    def test_location_shift_carries_elbow_wrist_and_pixels(self):
        sp = spec("location", "shift_down", 3, "dominant")
        c, masks, dirs = apply_specs(self.base, self.roles, self.segs, [sp])
        hand = "right"
        t = int(np.flatnonzero(masks["dominant.location"])[len(np.flatnonzero(masks["dominant.location"])) // 2])
        d_palm = (c[f"{hand}_body"][t, [0, 5, 9, 13, 17]].mean(0)
                  - self.base[f"{hand}_body"][t, [0, 5, 9, 13, 17]].mean(0))
        np.testing.assert_allclose(d_palm, [0.0, -0.7], atol=1e-6)
        for j in (14, 16):                                   # right elbow, right wrist
            np.testing.assert_allclose(c["pose_body"][t, j] - self.base["pose_body"][t, j], d_palm, atol=1e-6)
        # image coordinates stay consistent with body coordinates
        back = to_body(c["pose_px"], c["body_origin_px"], c["body_scale_px"], c["body_x_axis"], c["body_up_axis"])
        np.testing.assert_allclose(back[t, [14, 16]], c["pose_body"][t, [14, 16]], atol=1e-6)
        self.assertEqual(dirs[0]["vector"], [0, -0.7])
        np.testing.assert_array_equal(c["pose_body"][:, 13], self.base["pose_body"][:, 13])   # other arm

    def test_outward_direction_sign(self):
        _, _, d = apply_specs(self.base, self.roles, self.segs, [spec("location", "shift_outward", 1, "dominant")])
        self.assertLess(d[0]["vector"][0], 0)                 # right hand outward = -X (signer's right)
        _, _, d = apply_specs(self.base, self.roles, self.segs, [spec("location", "shift_outward", 1, "nondominant")])
        self.assertGreater(d[0]["vector"][0], 0)

    def test_amplitude_scales_depth_around_anchor(self):
        hand = "right"
        labels, ar = self.segs[hand]["labels"], self.segs[hand]["active_range"]
        s0, e0, _ = movement_segment(labels, ar, palm_speed(self.base, hand))
        c, _, _ = apply_specs(self.base, self.roles, self.segs, [spec("movement", "amplitude_large", 3, "dominant")])
        D0, D1 = self.base[f"{hand}_depth"], c[f"{hand}_depth"]
        ok = np.isfinite(D0[s0:e0 + 1])
        np.testing.assert_allclose((D1[s0:e0 + 1] - D0[s0])[ok], 2.2 * (D0[s0:e0 + 1] - D0[s0])[ok], atol=1e-9)
        np.testing.assert_array_equal(D1[:s0], D0[:s0])

    def test_repeat_lengthens_and_marks_new_timeline(self):
        s = self.by_tag["dominant.movement.repeat.s2"]
        n = self.by_tag["none"]
        self.assertGreater(s["T"], n["T"])
        self.assertEqual(len(s["modified"]), s["T"])
        self.assertTrue(s["modified"][:, TARGETS.index("dominant.movement")].any())
        self.assertFalse(np.delete(s["modified"], TARGETS.index("dominant.movement"), axis=1).any())

    def test_raw_effects_normalise_to_effect_ratios(self):
        from isl.synthetic import recompute
        c, _, _ = apply_specs(self.base, self.roles, self.segs, [spec("handshape", "curl_fingers", 3, "dominant")])
        A0, A1 = recompute(self.raw, self.base)[2], recompute(self.raw, c)[2]
        spread = {"location_hold_radius": 0.1, "orientation_normal_loo_deg": 10.0,
                  "orientation_finger_loo_deg": 10.0, "movement_core_dtw_median": 0.2,
                  "handshape_mad": {k: 0.05 for k in raw_effects(A0, A1, "right")["handshape_deltas"]}}
        self.assertEqual(normalise_effects(raw_effects(A0, A1, "right"), spread),
                         effect_ratios(A0, A1, "right", spread))
        self.assertGreater(normalise_effects(raw_effects(A0, A1, "right"), spread)["handshape"], 2.0)

    def test_bundle_round_trip(self):
        B = to_bundle(self.samples)
        self.assertEqual(B["offsets"][-1], len(B["X"]))
        for i, s in enumerate(self.samples):
            a, b = B["offsets"][i], B["offsets"][i + 1]
            np.testing.assert_array_equal(B["X"][a:b], s["X"].astype(np.float32))
            np.testing.assert_array_equal(B["labels"][i], s["labels"])

    def test_source_clean_not_modified(self):
        before = self.base["right_body"].copy()
        apply_specs(self.base, self.roles, self.segs, [spec("location", "shift_up", 3, "dominant"),
                                                         spec("movement", "repeat", 2, "dominant")])
        np.testing.assert_array_equal(before, self.base["right_body"])


if __name__ == "__main__":
    unittest.main()
