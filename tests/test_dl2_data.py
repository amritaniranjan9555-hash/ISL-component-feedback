"""Tests for DL-2 data preparation: synthetic errors, aligned pairs, splits,
metrics, recording sessions and the experimental session scorer."""

import csv
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from isl.experimental.session_scoring import median_null, session_min_null, session_min_statistic  # noqa: E402
from isl.metrics import binary_prf, component_report, flag_matrix, localisation_report  # noqa: E402
from isl.synthetic import (COMPONENTS, movement_segment, phase_weights, remap_frames, rotate,  # noqa: E402
                           spec, time_warp_index)

LM = ROOT / "landmarks/Greetings/55. Thank you/MVI_9986.npz"
FEAT = ROOT / "features/Greetings/55. Thank you/MVI_9986.npz"
SESS = ROOT / "reports/recording_sessions.csv"


class TestHelpers(unittest.TestCase):
    def test_rotation_is_rigid(self):
        rng = np.random.default_rng(0)
        P = rng.random((21, 3))
        Q = rotate(P, P[0], np.array([0.3, 1.0, -0.2]), 1.1)
        d = lambda X: np.linalg.norm(X[:, None] - X[None], axis=-1)  # noqa: E731
        np.testing.assert_allclose(d(P), d(Q), atol=1e-12)

    def test_phase_weights_ramp(self):
        labels = np.array(["rest"] * 3 + ["move"] * 3 + ["hold"] * 2 + ["move"] * 3 + ["hold"] * 2 + ["move"] * 3 + ["rest"] * 2)
        w = phase_weights(labels, (3, 15), len(labels))
        self.assertEqual(w[:3].tolist(), [0, 0, 0])
        self.assertTrue((np.diff(w[3:7]) > 0).all())
        self.assertTrue((w[6:13] == 1).all())
        self.assertTrue((np.diff(w[12:16]) < 0).all())
        self.assertEqual(w[16:].tolist(), [0, 0])

    def test_movement_segment_rules(self):
        labels = np.array(["move"] * 3 + ["hold"] * 2 + ["move"] * 4 + ["hold"] * 2 + ["move"] * 3)
        self.assertEqual(movement_segment(labels, (0, 13)), (4, 9, 13))
        one = np.array(["move"] * 3 + ["hold"] * 2 + ["move"] * 9)
        self.assertEqual(movement_segment(one, (0, 13)), (4, 9, 13))
        none = np.array(["move"] * 14)
        speed = np.array([5, 5, 5, 4, 3, 1, 2, 3, 0.5, 3, 4, 5, 5, 5.0])
        s, e, b = movement_segment(none, (0, 13), speed)
        self.assertEqual(s, 5)          # FIRST local minimum below median, not the global one (8)

    def test_remap_and_time_warp(self):
        idx = time_warp_index(20, 0.75)
        self.assertEqual(len(idx), 15)
        self.assertTrue((np.diff(idx) >= 0).all())
        c = {"T": 4, "fps": 15.0, "a": np.arange(4), "m": np.array([1, 0, 1, 1], bool),
             "body_x_axis": np.array([1.0, 0.0]), "timestamps_ms": np.arange(4), "frame_indices": np.arange(4)}
        r = remap_frames(c, [0, 1, 1, 2, 3])
        self.assertEqual(r["T"], 5)
        self.assertEqual(r["a"].tolist(), [0, 1, 1, 2, 3])
        self.assertEqual(r["m"].tolist(), [True, False, False, True, True])
        self.assertEqual(r["body_x_axis"].tolist(), [1.0, 0.0])


@unittest.skipUnless(LM.exists() and FEAT.exists() and SESS.exists(), "data not available")
class TestSyntheticOnRealData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from isl.cleaning import clean_sequence
        from isl.landmarks_io import load_landmarks, load_npz
        from isl.synthetic import apply_errors, apply_time_warp, recompute
        cls.raw = load_landmarks(LM)
        cls.clean = clean_sequence(cls.raw)
        cls.stored = load_npz(FEAT)
        _, segs, cls.A0 = recompute(cls.raw, cls.clean)
        cls.labels, cls.ar = segs["right"]["labels"], segs["right"]["active_range"]
        cls.apply = staticmethod(lambda specs: apply_errors(cls.raw, cls.clean, "right", specs, cls.labels, cls.ar))
        cls.recompute = staticmethod(lambda c: recompute(cls.raw, c)[2])
        cls.warp = staticmethod(apply_time_warp)

    def groups_equal(self, A, groups, atol=0.0):
        for g in groups:
            a, b = A[f"{g}_right"], self.A0[f"{g}_right"]
            ok = np.isfinite(a) & np.isfinite(b)
            self.assertTrue(np.array_equal(np.isnan(a), np.isnan(b)), g)
            np.testing.assert_allclose(a[ok], b[ok], atol=atol, err_msg=g)

    def test_untouched_equals_stored_features(self):
        for k in ("handshape_right", "location_right", "movement_right", "orientation_right",
                  "segment_labels_right", "right_valid"):
            self.assertTrue(np.array_equal(self.A0[k], self.stored[k]) if self.A0[k].dtype.kind in "UbS"
                            else np.array_equal(self.A0[k], self.stored[k], equal_nan=True), k)

    def test_raw_and_clean_not_modified(self):
        before = self.clean["right_world_body"].copy()
        self.apply([spec("handshape", "curl_fingers", 3), spec("orientation", "rotate_forearm_pos", 3)])
        np.testing.assert_array_equal(before, self.clean["right_world_body"])

    def test_handshape_errors_isolated(self):
        for t in ("curl_fingers", "curl_index", "spread_fingers", "thumb_tuck", "straighten_fingers"):
            c, masks, _ = self.apply([spec("handshape", t, 2)])
            A = self.recompute(c)
            self.groups_equal(A, ("location", "movement"))
            self.groups_equal(A, ("orientation",), atol=1e-9)
            self.assertFalse(np.allclose(np.nan_to_num(A["handshape_right"]), np.nan_to_num(self.A0["handshape_right"])), t)
            self.assertTrue(masks["handshape"].any() and not masks["location"].any())

    def test_bone_lengths_preserved_by_handshape_and_orientation(self):
        W0 = self.clean["right_world_body"]
        bones = [(0, 1), (1, 2), (2, 3), (3, 4), (5, 6), (6, 7), (7, 8), (17, 18), (18, 19), (19, 20)]
        for comp, t in (("handshape", "curl_fingers"), ("handshape", "spread_fingers"),
                        ("handshape", "thumb_tuck"), ("orientation", "flex_wrist")):
            c, _, _ = self.apply([spec(comp, t, 3)])
            W = c["right_world_body"]
            ok = np.isfinite(W0).all(axis=(1, 2))
            for u, v in bones:
                np.testing.assert_allclose(np.linalg.norm(W[ok, u] - W[ok, v], axis=1),
                                           np.linalg.norm(W0[ok, u] - W0[ok, v], axis=1), atol=1e-9)

    def test_curl_increases_flexion(self):
        c, _, _ = self.apply([spec("handshape", "curl_fingers", 2)])
        A = self.recompute(c)
        ok = np.isfinite(A["handshape_right"]).all(1)
        idx_pip = 4   # index_pip_flex_deg
        self.assertGreater(np.mean(A["handshape_right"][ok, idx_pip]), np.mean(self.A0["handshape_right"][ok, idx_pip]) + 10)

    def test_orientation_errors_isolated(self):
        for t in ("rotate_forearm_pos", "rotate_forearm_neg", "flex_wrist"):
            c, _, _ = self.apply([spec("orientation", t, 2)])
            A = self.recompute(c)
            self.groups_equal(A, ("location", "movement"))
            self.groups_equal(A, ("handshape",), atol=1e-6)   # rotation-invariant (arccos rounding)

    def test_location_shift_isolated(self):
        c, masks, _ = self.apply([spec("location", "shift_down", 2)])
        A = self.recompute(c)
        self.groups_equal(A, ("handshape", "orientation"))
        w = phase_weights(self.labels, self.ar, self.clean["T"])
        plateau = (w == 1) & np.isfinite(A["location_right"][:, 1])
        np.testing.assert_allclose(A["location_right"][plateau, 1] - self.A0["location_right"][plateau, 1],
                                   -0.45, atol=1e-9)

    def test_masks_preserved(self):
        for specs in ([spec("location", "shift_down", 3)], [spec("movement", "direction", 3)],
                      [spec("handshape", "curl_fingers", 3)]):
            c, _, _ = self.apply(specs)
            for h in ("left", "right"):
                np.testing.assert_array_equal(c[f"{h}_valid"], self.clean[f"{h}_valid"])
                self.assertTrue(np.array_equal(np.isnan(c[f"{h}_body"]), np.isnan(self.clean[f"{h}_body"])))

    def test_repeat_remaps_everything(self):
        c, masks, _ = self.apply([spec("movement", "repeat", 2)])
        self.assertGreater(c["T"], self.clean["T"])
        for k, v in c.items():
            if isinstance(v, np.ndarray) and v.ndim and k not in ("body_x_axis", "body_up_axis"):
                self.assertEqual(v.shape[0], c["T"], k)
        self.assertEqual(len(masks["movement"]), c["T"])
        self.assertTrue(masks["movement"].any())
        A = self.recompute(c)
        self.assertEqual(len(A["movement_right"]), c["T"])

    def test_movement_errors_do_not_touch_hand_shape_or_orientation(self):
        for t in ("amplitude_large", "direction", "truncate"):
            c, _, _ = self.apply([spec("movement", t, 2)])
            A = self.recompute(c)
            self.groups_equal(A, ("handshape", "orientation"))

    def test_time_warp_positive_keeps_masks_consistent(self):
        c = self.warp(self.clean, 0.75)
        A = self.recompute(c)
        self.assertEqual(len(A["right_valid"]), c["T"])
        nan_rows = ~np.isfinite(A["handshape_right"]).all(1)
        self.assertTrue(np.array_equal(nan_rows, ~A["handshape_right_valid"]))

    def test_severity_increases_effect(self):
        from isl.dl2_data import effect_ratios, reference_spread, sign_sources
        items, roles = sign_sources("Thank you")
        refs = [i for i in items if i["usable"] and i["session"] != "S1"]
        spread = reference_spread(refs, "right")
        for comp, t in (("handshape", "curl_fingers"), ("location", "shift_down"),
                        ("orientation", "rotate_forearm_pos")):
            eff = [effect_ratios(self.A0, self.recompute(self.apply([spec(comp, t, s)])[0]), "right", spread)[comp]
                   for s in (1, 2, 3)]
            self.assertTrue(eff[0] < eff[1] < eff[2], (comp, eff))


@unittest.skipUnless(FEAT.exists() and SESS.exists(), "data not available")
class TestPairs(unittest.TestCase):
    def test_align_pair_shapes_and_masks(self):
        from isl.dl2_data import FEATURE_NAMES, MASK_NAMES, align_pair, handshape_std, sign_sources
        items, roles = sign_sources("Thank you")
        a = next(i for i in items if i["stem"] == "MVI_9986")
        r = next(i for i in items if i["stem"] == "MVI_9949")
        pair, _ = align_pair(a["F"], a["seg"], r["F"], r["seg"], roles, handshape_std())
        L = len(pair["path"])
        self.assertEqual(pair["attempt_x"].shape, (L, len(FEATURE_NAMES)))
        self.assertEqual(pair["reference_mask"].shape, (L, len(MASK_NAMES)))
        self.assertTrue((np.diff(pair["path"], axis=0) >= 0).all())
        # mask False <=> all of that group's columns are NaN
        col = 0
        for g, size in (("handshape", 29), ("location", 7), ("movement", 9), ("orientation", 6)) * 2:
            m = pair["attempt_mask"][:, col // 51 * 4 + ["handshape", "location", "movement", "orientation"].index(g)]
            block = pair["attempt_x"][:, col:col + size]
            self.assertTrue(np.isfinite(block[m][:, :2]).all())
            self.assertTrue(np.isnan(block[~m]).all())
            col += size
        self_pair, _ = align_pair(a["F"], a["seg"], a["F"], a["seg"], roles, handshape_std())
        self.assertTrue((self_pair["path"][:, 0] == self_pair["path"][:, 1]).all())
        self.assertAlmostEqual(self_pair["movement_distance"], 0.0)

    def test_fold_masks_no_leakage(self):
        from isl.dl2_data import fold_masks
        a = np.array(["S1", "S1", "S2", "S3", "S2"])
        r = np.array(["S2", "S3", "S1", "S2", "S3"])
        train, test = fold_masks(a, r, "S1")
        self.assertEqual(test.tolist(), [True, True, False, False, False])
        self.assertEqual(train.tolist(), [False, False, False, True, True])
        self.assertFalse((train & test).any())

    def test_sample_pairs_file(self):
        p = ROOT / "dl2_data/pairs/55_thank_you_diagnostic/pairs.npz"
        if not p.exists():
            self.skipTest("sample not built")
        from isl.dl2_data import fold_masks
        d = np.load(p)
        self.assertFalse((d["attempt_session"] == d["reference_session"]).any())
        off = d["pair_offsets"]
        self.assertEqual(off[-1], len(d["attempt_x"]))
        self.assertEqual(len(off) - 1, len(d["labels"]))
        for f in set(d["fold"].tolist()):
            tr, te = fold_masks(d["attempt_session"], d["reference_session"], f)
            self.assertFalse(set(d["pair_id"][tr]) & set(d["pair_id"][te]))
            srcs_tr = {pid.split("|")[0].split("/")[1] for pid in d["pair_id"][tr]}
            srcs_te = {pid.split("|")[0].split("/")[1] for pid in d["pair_id"][te]}
            self.assertFalse(srcs_tr & srcs_te)


class TestMetrics(unittest.TestCase):
    def test_prf(self):
        m = binary_prf([1, 1, 0, 0, 1], [1, 0, 0, 1, 1])
        self.assertEqual((m["tp"], m["fp"], m["fn"], m["tn"]), (2, 1, 1, 1))
        self.assertAlmostEqual(m["f1"], 2 / 3)

    def test_component_report_and_flag_matrix(self):
        Y = np.array([[0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 1, 0]])
        P = np.array([[0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]])
        rep = component_report(Y, P)
        self.assertEqual(rep[COMPONENTS[0]]["f1"], 1.0)
        fm = flag_matrix(Y, P)
        self.assertEqual(fm["correct"][COMPONENTS[3]], 1.0)
        self.assertEqual(fm["handshape_only"]["handshape"], 1.0)
        self.assertEqual(fm["multiple"]["n"], 1)

    def test_localisation(self):
        t = [np.array([[1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]], bool)]
        p = [np.array([[1, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0]], bool)]
        r = localisation_report(t, p)
        self.assertAlmostEqual(r["handshape"]["mean_iou"], 1 / 3)


class TestSessionScoring(unittest.TestCase):
    def test_statistic_and_null(self):
        d = [0.1, 0.12, 0.5, 0.55, None]
        s = ["A", "A", "B", "B", "B"]
        self.assertAlmostEqual(session_min_statistic(d, s), 0.11)
        self.assertAlmostEqual(session_min_statistic(d, s, exclude_session="A"), 0.525)
        D = np.array([[0, 1, 5.0], [1, 0, 6.0], [5, 6, 0.0]])
        self.assertEqual(session_min_null(D, ["A", "A", "B"]), [5.0, 6.0, 5.5])
        self.assertEqual(median_null(D), [3.0, 3.5, 5.5])


@unittest.skipUnless(SESS.exists(), "sessions not recovered")
class TestSessions(unittest.TestCase):
    def test_sessions_file(self):
        rows = list(csv.DictReader(open(SESS)))
        self.assertEqual(len(rows), 190)
        self.assertTrue(all(r["signer_id"] == "unknown" for r in rows))
        self.assertEqual(len({r["session_id"] for r in rows}), 6)
        by = {}
        for r in rows:
            by.setdefault(r["session_id"], []).append(r)
        for sid, rs in by.items():
            self.assertEqual(len({r["body_serial"] for r in rs}), 1, sid)       # one camera per session
            rs.sort(key=lambda r: int(r["position_in_session"]))
            ids = [int(r["sign_folder"].split(".")[0]) for r in rs]
            self.assertEqual(ids, sorted(ids), sid)                                 # signs in order
            self.assertEqual(len(set(ids)), 9, sid)                                 # all 9 signs


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(FEAT.exists() and SESS.exists(), "data not available")
class TestScriptsEndToEnd(unittest.TestCase):
    """generate -> prepare pairs -> evaluate on a tiny sample in a temp folder."""

    def test_pipeline_scripts(self):
        import json
        import subprocess
        import tempfile
        py = sys.executable
        with tempfile.TemporaryDirectory() as d:
            syn, pairs, ev = Path(d) / "syn", Path(d) / "pairs", Path(d) / "eval"
            for cmd in ([py, "scripts/generate_synthetic_errors.py", "--sign", "Thank you", "--sources", "2",
                         "--severities", "3", "--multi", "1", "--out", str(syn)],
                        [py, "scripts/prepare_dtw_pairs.py", "--synthetic", str(syn), "--refs-per-attempt", "2",
                         "--out", str(pairs)],
                        [py, "scripts/evaluate_component_baseline.py", "--synthetic", str(syn), "--out", str(ev)]):
                r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            rows = list(csv.DictReader(open(syn / "manifest.csv")))
            self.assertTrue(all(r["status"] == "ok" for r in rows))
            for r in rows:                       # labels match the spec exactly
                specs = json.loads(r["spec_json"])
                targeted = {s["component"] for s in specs} if isinstance(specs, list) else set()
                self.assertEqual({c for c in COMPONENTS if r[f"label_{c}"] == "1"}, targeted)
            p = np.load(pairs / "pairs.npz")
            self.assertFalse((p["attempt_session"] == p["reference_session"]).any())
            self.assertEqual(p["attempt_x"].shape[1], 103)
            res = json.loads((ev / "results.json").read_text())
            self.assertIn("by_session_diagnostics", res["scorers"]["baseline"]["all"])
