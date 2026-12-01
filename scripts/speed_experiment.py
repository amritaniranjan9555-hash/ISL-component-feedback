#!/usr/bin/env python3
"""
Experiment 0 (speed robustness, DIAGNOSTIC ONLY): the CURRENT tcn_v3 bundle,
sign check and hints under interpolated temporal variants, plus three
sign-check diagnostics. Nothing here changes the app, the bundle, thresholds or
the feedback policy. Config: configs/speed_experiment.json.

Data (fold 5 of loso6; verified against the repository at run time):
  * evaluated: the fold's role=="val" clips (session S1, 36 clips) --
      correct clips, their clear single handshape/orientation synthetic errors
      (regenerated from the stored specs), and each clip presented as each of
      the 8 other signs (wrong-sign presentations);
  * references for hints: configs/bundles/tcn_v3_hint_references.json (built
      from fold 5 TRAINING sessions S2-S5 only; checked here);
  * every clip access goes through open_clip(), which refuses any role other
      than train/val -> the fold's test session (S6) cannot be opened.

Per clip x variant:
  A0  current model: component decisions (fixed thresholds), sign check
  A1  sign check with velocities rescaled by the KNOWN local time-map factor
      (ORACLE diagnostic: needs the true warp; NOT a deployable method)
  A2  sign check with the movement streams masked out
  A3  sign check on the clip cropped to the signing window +/- 5 frames
  H1  current hints (all-signing-frame averages)
Duplication controls (nearest-frame, as in training augmentation and the earlier
probe) are run for A0 on correct clips and wrong-sign presentations.

Thresholds are the bundle's (fitted on S1 at natural speed); they are NOT
refitted. A1-A3 change the score distribution, so their gate rates at the
fixed threshold are not meaningful; their threshold-free measures (score
change vs their own x1.00, AUROC own vs other sign) are reported instead.

Uncertainty: bootstrap over clips (all 36 clips come from ONE session, so no
signer/session-level resampling is possible: CIs describe within-session
variability only). Paired bootstrap for differences vs x1.00.

    python scripts/speed_experiment.py [--out reports/speed] [--limit N]   (compute node, ~15 min)
Outputs: <out>/exp0_results.json, exp0_summary.md, exp0_log.txt
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402

from isl import speed_variants as sv  # noqa: E402
from isl.descriptors import hand_descriptors  # noqa: E402
from isl.features_v2 import MASK_NAMES_V2, compute_features_v2, role_hands, wrist_depth  # noqa: E402
from isl.hints import HintReferences, handshape_hints, parse_hint_type  # noqa: E402
from isl.landmarks_io import landmark_path, load_landmarks, read_inventory  # noqa: E402
from isl.model.data import MOVEMENT_COLS, normalise  # noqa: E402
from isl.model.evaluate import _score, auroc  # noqa: E402
from isl.model.infer import Bundle, calibrated_targets, hand_quality_by_role  # noqa: E402
from isl.pipeline import process  # noqa: E402
from isl.synthesis_v2 import apply_specs, label_status, load_bundle  # noqa: E402
from isl.synthetic import copy_clean, recompute, remap_frames, time_warp_index  # noqa: E402

TARGETS4 = ["dominant.handshape", "dominant.orientation", "nondominant.handshape", "nondominant.orientation"]
MOVE_MASKS = [MASK_NAMES_V2.index("dominant.movement"), MASK_NAMES_V2.index("nondominant.movement")]


class RoleGuard:
    """The only way the harness opens a clip: refuses anything that is not train/val."""

    def __init__(self, role_map, allowed):
        self.role, self.allowed, self.opened = role_map, set(allowed), []

    def open_clip(self, file_path):
        r = self.role.get(file_path)
        if r not in self.allowed:
            raise PermissionError(f"refusing to open {file_path!r} (role {r!r})")
        self.opened.append(file_path)
        return load_landmarks(landmark_path(file_path))


def load_judge():
    spec = importlib.util.spec_from_file_location("vdh", ROOT / "scripts" / "validate_direction_hints.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.judge


@torch.no_grad()
def forward_all_signs(bundle, X, M):
    """One batched pass presenting the clip as every sign: (clip logits (9,8), match logits (9,)).
    DTW bundles (tcn_v4): one pass per sign through the app's model_outputs, which re-times the
    clip onto THAT sign's template and maps frame outputs back to the clip's own frames."""
    if getattr(bundle, "templates", None) is not None:
        from isl.model.infer import model_outputs
        outs = [model_outputs(bundle, X, M, s) for s in bundle.signs]
        return (np.stack([o["clip"] for o in outs]), np.array([o["match"] for o in outs]),
                np.stack([o["frame"] for o in outs]))
    n = len(bundle.signs)
    Xn = torch.as_tensor(np.repeat(normalise(X, bundle.scaler)[None], n, 0))
    Mt = torch.as_tensor(np.repeat(np.asarray(M, bool)[None], n, 0))
    pad = torch.ones(n, len(X), dtype=torch.bool)
    out = bundle.model(Xn, Mt, pad, torch.arange(n))
    return out["clip"].numpy(), out["match"].numpy(), out["frame"].numpy()


@torch.no_grad()
def forward_one(bundle, X, M, sign_idx):
    if getattr(bundle, "templates", None) is not None:
        from isl.model.infer import model_outputs
        o = model_outputs(bundle, X, M, bundle.signs[sign_idx])
        return {"clip": o["clip"], "frame": o["frame"], "match": o["match"]}
    Xn = torch.as_tensor(normalise(X, bundle.scaler)[None])
    out = bundle.model(Xn, torch.as_tensor(np.asarray(M, bool)[None]), torch.ones(1, len(X), dtype=torch.bool),
                       torch.tensor([sign_idx]))
    return {"clip": out["clip"][0].numpy(), "frame": out["frame"][0].numpy(), "match": float(out["match"][0])}


def features(raw, c):
    feats, segs, arr = recompute(raw, c)
    F2 = compute_features_v2(raw, c, feats, "right")
    return F2["X"], F2["M"], arr


def match_scores(bundle, logits):
    return [float(_score(z, bundle.calibration["match"])) for z in logits]


def evaluate_variant(bundle, raw, c, sign, roles, two_handed, refs, src=None, margin=5):
    t0 = time.perf_counter()
    X, M, arr = features(raw, c)
    t_feat = time.perf_counter() - t0
    q = hand_quality_by_role(arr, roles)
    ar = q["dominant"]["active_range"]
    si = bundle.signs.index(sign)
    t1 = time.perf_counter()
    clip, match, frame = forward_all_signs(bundle, X, M)
    t_model = time.perf_counter() - t1
    tg = calibrated_targets(bundle, {"clip": clip[si], "frame": frame[si]}, tuple(ar) if ar else None)
    rec = {"T": int(c["T"]), "signing_detected": ar is not None,
           "usable": {r: bool(q[r]["usable"]) for r in roles},
           "coverage": {r: float(q[r]["active_coverage"]) for r in roles},
           "targets": {}, "A0_match": match_scores(bundle, match), "t_feat_ms": t_feat * 1000,
           "t_model_ms": t_model * 1000}
    for t in TARGETS4:
        role = t.split(".")[0]
        if role == "nondominant" and not two_handed:
            continue
        if not q[role]["usable"]:
            rec["targets"][t] = None                    # not assessable: excluded from flag metrics
            continue
        rec["targets"][t] = {"score": tg[t]["score"], "decision": tg[t]["decision"]}
    # A1 (oracle): undo the known local speed change in the velocity features
    if src is not None:
        Xa = X.copy()
        Xa[:, MOVEMENT_COLS] = Xa[:, MOVEMENT_COLS] * sv.local_duration_factor(src)[:, None]
        rec["A1_match"] = match_scores(bundle, forward_all_signs(bundle, Xa, M)[1])
    # A2: movement streams masked out
    Xb, Mb = X.copy(), M.copy()
    Xb[:, MOVEMENT_COLS] = np.nan
    Mb[:, MOVE_MASKS] = False
    rec["A2_match"] = match_scores(bundle, forward_all_signs(bundle, Xb, Mb)[1])
    # A3: rest trimmed to the signing window +/- margin
    if ar is not None:
        lo, hi = max(0, ar[0] - margin), min(len(X) - 1, ar[1] + margin)
        rec["A3_match"] = match_scores(bundle, forward_all_signs(bundle, X[lo:hi + 1], M[lo:hi + 1])[1])
    # H1: current hints
    rec["hints"] = {}
    for role, hand in roles.items():
        if (role == "nondominant" and not two_handed) or not q[role]["usable"]:
            continue
        rec["hints"][role] = [h["type"] for h in handshape_hints(hand_descriptors(arr, hand), sign, role, refs,
                                                                   max_hints=99)]
    return rec, arr


# ----------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------

def boot(values_by_clip, n, seed, paired_base=None):
    """Mean over clips of per-clip values (NaN-aware) with a 95% bootstrap CI over
    clips; if paired_base is given, the CI is for (values - base), paired by clip."""
    v = np.asarray(values_by_clip, float)
    ok = np.isfinite(v) if paired_base is None else np.isfinite(v) & np.isfinite(np.asarray(paired_base, float))
    if not ok.any():
        return {"value": None, "ci95": [None, None], "n_clips": 0}
    d = v[ok] - (np.asarray(paired_base, float)[ok] if paired_base is not None else 0.0)
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return {"value": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "n_clips": int(ok.sum())}


def boot_auroc(own, other, n, seed):
    """AUROC own-sign vs other-sign match scores, bootstrap over clips."""
    own, other = np.asarray(own, float), np.asarray(other, float)        # (C,), (C, 8)
    ok = np.isfinite(own) & np.isfinite(other).all(1)
    own, other = own[ok], other[ok]
    if len(own) < 3:
        return {"value": None, "ci95": [None, None], "n_clips": int(len(own))}

    def a(idx):
        return auroc(np.r_[own[idx], other[idx].ravel()], np.r_[np.ones(len(idx)), np.zeros(other[idx].size)])
    rng = np.random.default_rng(seed)
    bs = [a(rng.integers(0, len(own), len(own))) for _ in range(n)]
    return {"value": float(a(np.arange(len(own)))), "ci95": [float(np.percentile(bs, 2.5)),
                                                             float(np.percentile(bs, 97.5))], "n_clips": int(len(own))}


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports" / "speed"))
    ap.add_argument("--limit", type=int, help="first N clips only (smoke run)")
    ap.add_argument("--config", default=str(ROOT / "configs" / "speed_experiment.json"))
    args = ap.parse_args()
    t_start = time.time()
    cfg_path = Path(args.config)
    cfg = json.loads(cfg_path.read_text())
    torch.set_num_threads(4)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = []

    def say(msg):
        log.append(f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}")
        print(msg, flush=True)

    # ---- data roles, verified against the repository ----------------------
    folds = json.loads((ROOT / "configs" / f"folds_{cfg['scheme']}.json").read_text())
    fold = folds["folds"][cfg["fold"]]
    bundle = Bundle(ROOT / cfg["bundle_manifest"])
    assert bundle.manifest["fold"] == cfg["fold"] and bundle.manifest["scheme"] == cfg["scheme"]
    assert bundle.manifest["sessions"]["val"] == fold["val_sessions"]
    sessions = {r["file_path"]: r["session_id"] for r in csv.DictReader(open(ROOT / "reports" / "recording_sessions.csv"))}
    guard = RoleGuard(fold["role"], cfg["allowed_roles"])
    inv = {r["file_path"]: r for r in read_inventory()}
    clips = sorted(p for p, r in fold["role"].items() if r == cfg["evaluate_role"])
    assert all(sessions[p] in fold["val_sessions"] for p in clips), "evaluation clip outside the validation session"
    assert not set(fold["test_sessions"]) & {sessions[p] for p in clips}
    refs = HintReferences(ROOT / cfg["hint_references"])
    assert set(refs.meta["reference_sessions"]) == set(fold["train_sessions"]), "hint references not training-only"
    spreads = json.loads((ROOT / "dl2_data" / "synth_v2" / f"spreads_{cfg['scheme']}.json").read_text())
    judge = load_judge()
    if args.limit:
        clips = clips[:args.limit]
    say(f"fold {cfg['fold']} val sessions {fold['val_sessions']}: {len(clips)} evaluation clips; "
        f"test sessions {fold['test_sessions']} are refused by the guard")
    roles = role_hands("right")
    V = cfg["variants"]

    per_clip = []
    for ci, path in enumerate(clips):
        sign = inv[path]["sign_name"]
        two = sign in bundle.two_handed
        raw = guard.open_clip(path)
        clean, _, segs = process(raw)
        base = copy_clean(clean)
        for h in ("left", "right"):
            base[f"{h}_depth"] = wrist_depth(raw, clean, h)
        labels = segs["right"]["labels"]
        maps = sv.variant_maps(base["T"], labels, V)
        clip_rec = {"path": path, "sign": sign, "two_handed": two, "variants": {}, "dup": {}, "errors": []}
        for name, src in maps.items():
            clip_rec["variants"][name], _ = evaluate_variant(bundle, raw, sv.resample_clean(base, src), sign, roles,
                                                             two, refs, src, cfg["rest_trim_margin_frames"])
        for f in cfg["duplication_controls"]:
            c = remap_frames(base, time_warp_index(base["T"], f))
            clip_rec["dup"][f"dup_x{f:.2f}"], _ = evaluate_variant(bundle, raw, c, sign, roles, two, refs, None,
                                                                   cfg["rest_trim_margin_frames"])
        # ---- clear single handshape / orientation synthetic errors --------
        bpath = ROOT / "dl2_data" / "synth_v2" / Path(path).parent.name / f"{Path(path).stem}.npz"
        samples, _ = load_bundle(bpath)
        src_desc = {h: hand_descriptors(recompute(raw, base)[2], h) for h in ("left", "right")}
        si = bundle.signs.index(sign)
        for s in samples:
            meta = s["meta"]
            if meta["kind"] != "single":
                continue
            sp = meta["specs"][0]
            if sp["component"] not in cfg["synthetic_errors"]["components"]:
                continue
            target = f"{sp['role']}.{sp['component']}"
            if label_status(meta, spreads[sign][str(cfg["fold"])])[target]["status"] != "clear":
                continue
            c_err, _, _ = apply_specs(base, roles, segs, meta["specs"])
            hand = roles[sp["role"]]
            att_desc = hand_descriptors(recompute(raw, c_err)[2], hand)          # unwarped: ground truth
            err_rec = {"tag": meta["tag"], "target": target, "by_variant": {}}
            for name, src in maps.items():
                X, M, arr = features(raw, sv.resample_clean(c_err, src))
                q = hand_quality_by_role(arr, roles)
                if not q[sp["role"]]["usable"]:
                    err_rec["by_variant"][name] = None
                    continue
                ar = q["dominant"]["active_range"]
                o = forward_one(bundle, X, M, si)
                tg = calibrated_targets(bundle, o, tuple(ar) if ar else None)[target]
                flagged = tg["decision"] == "error"
                hint_ok = None
                if sp["component"] == "handshape" and flagged:
                    hs = handshape_hints(hand_descriptors(arr, hand), sign, sp["role"], refs, max_hints=99)
                    ref_vals = refs.values(sign, sp["role"])
                    verdicts = [judge(parse_hint_type(h["type"])[0], {"direction": parse_hint_type(h["type"])[1]},
                                      att_desc, src_desc[hand], ref_vals[parse_hint_type(h["type"])[0]])
                                for h in hs]
                    hint_ok = {"any_correct": "correct" in verdicts, "n_wrong": verdicts.count("wrong"),
                               "n_hints": len(verdicts)}
                err_rec["by_variant"][name] = {"flagged": flagged, "hint": hint_ok}
            clip_rec["errors"].append(err_rec)
        per_clip.append(clip_rec)
        say(f"[{ci + 1}/{len(clips)}] {sign:15s} {Path(path).stem}: {len(clip_rec['errors'])} clear errors")

    # ---- metrics ------------------------------------------------------------
    B = cfg["bootstrap"]
    names = list(per_clip[0]["variants"])
    dup_names = list(per_clip[0]["dup"])
    tau = bundle.calibration["match"]["tau_score"]
    res = {"variants": {}, "dup_controls": {}}

    def recs(name):
        return [(pc, pc["variants"].get(name) or pc["dup"].get(name)) for pc in per_clip]

    def clip_vals(name, fn):
        return [fn(pc, r) for pc, r in recs(name)]

    def t_val(t, key):
        return lambda pc, r: (r["targets"].get(t) or {}).get(key) if r["targets"].get(t) else np.nan

    base_name = "x1.00"
    for name in names + dup_names:
        m = {}
        m["mean_frames"] = float(np.mean(clip_vals(name, lambda pc, r: r["T"])))
        m["signing_detected"] = boot(clip_vals(name, lambda pc, r: float(r["signing_detected"])), B["n"], B["seed"])
        m["dominant_usable"] = boot(clip_vals(name, lambda pc, r: float(r["usable"]["dominant"])), B["n"], B["seed"])
        m["dominant_active_coverage"] = boot(clip_vals(name, lambda pc, r: r["coverage"]["dominant"]), B["n"], B["seed"])
        m["nondominant_usable_two_handed"] = boot(clip_vals(name, lambda pc, r: float(r["usable"]["nondominant"])
                                                            if pc["two_handed"] else np.nan), B["n"], B["seed"])
        for t in TARGETS4:
            flag = clip_vals(name, lambda pc, r, t=t: float(r["targets"][t]["decision"] == "error")
                             if r["targets"].get(t) else np.nan)
            sc = clip_vals(name, t_val(t, "score"))
            sc0 = clip_vals(base_name, t_val(t, "score"))
            dec = clip_vals(name, t_val(t, "decision"))
            dec0 = clip_vals(base_name, t_val(t, "decision"))
            changed = [float(a != b) if isinstance(a, str) and isinstance(b, str) else np.nan for a, b in zip(dec, dec0)]
            m[f"false_flag:{t}"] = boot(flag, B["n"], B["seed"])
            m[f"abs_score_change:{t}"] = boot(np.abs(np.asarray(sc, float) - np.asarray(sc0, float)), B["n"], B["seed"])
            m[f"decision_changed:{t}"] = boot(changed, B["n"], B["seed"])
        anyf = clip_vals(name, lambda pc, r: float(any(v and v["decision"] == "error" for v in r["targets"].values())))
        m["any_false_flag"] = boot(anyf, B["n"], B["seed"])
        own = clip_vals(name, lambda pc, r: r["A0_match"][BUNDLE_SIGNS.index(pc["sign"])])
        own0 = clip_vals(base_name, lambda pc, r: r["A0_match"][BUNDLE_SIGNS.index(pc["sign"])])
        others = clip_vals(name, lambda pc, r: [s for k, s in enumerate(r["A0_match"]) if k != BUNDLE_SIGNS.index(pc["sign"])])
        m["A0_sign_gate_correct"] = boot([float(x < tau) for x in own], B["n"], B["seed"])
        m["A0_sign_gate_minus_x1"] = boot([float(x < tau) for x in own], B["n"], B["seed"], [float(x < tau) for x in own0])
        m["A0_wrong_sign_caught"] = boot([float(np.mean(np.asarray(o) < tau)) for o in others], B["n"], B["seed"])
        m["A0_match_score_change"] = boot(own, B["n"], B["seed"], own0)
        m["A0_auroc_own_vs_other"] = boot_auroc(own, others, B["n"], B["seed"])
        for d in ("A1", "A2", "A3"):
            key = f"{d}_match"
            if name in dup_names and d == "A1":
                continue
            o = clip_vals(name, lambda pc, r, key=key: r[key][BUNDLE_SIGNS.index(pc["sign"])] if key in r else np.nan)
            o0 = clip_vals(base_name, lambda pc, r, key=key: r[key][BUNDLE_SIGNS.index(pc["sign"])] if key in r else np.nan)
            ot = clip_vals(name, lambda pc, r, key=key: [s for k, s in enumerate(r[key]) if k != BUNDLE_SIGNS.index(pc["sign"])]
                           if key in r else [np.nan] * 8)
            m[f"{d}_match_score_change"] = boot(o, B["n"], B["seed"], o0)
            m[f"{d}_auroc_own_vs_other"] = boot_auroc(o, ot, B["n"], B["seed"])
            m[f"{d}_gate_at_fixed_tau_NOT_CALIBRATED"] = boot([float(x < tau) if np.isfinite(x) else np.nan for x in o],
                                                             B["n"], B["seed"])
        m["H1_hint_fires_correct"] = boot(clip_vals(name, lambda pc, r: float(any(len(v) for v in r["hints"].values()))
                                                    if r["hints"] else np.nan), B["n"], B["seed"])
        if name in names:
            for grp in TARGETS4:
                vals = []
                for pc in per_clip:
                    e = [er["by_variant"][name]["flagged"] for er in pc["errors"]
                         if er["target"] == grp and er["by_variant"].get(name) is not None]
                    vals.append(float(np.mean(e)) if e else np.nan)
                m[f"recall:{grp}"] = boot(vals, B["n"], B["seed"])
            hv, hw = [], []
            for pc in per_clip:
                e = [er["by_variant"][name]["hint"] for er in pc["errors"]
                     if er["target"].endswith("handshape") and er["by_variant"].get(name)
                     and er["by_variant"][name]["hint"] is not None]
                hv.append(float(np.mean([x["any_correct"] for x in e])) if e else np.nan)
                hw.append(float(np.sum([x["n_wrong"] for x in e]) / max(np.sum([x["n_hints"] for x in e]), 1)) if e else np.nan)
            m["hint_recall_flagged_handshape_errors"] = boot(hv, B["n"], B["seed"])
            m["hint_wrong_direction_share"] = boot(hw, B["n"], B["seed"])
        m["latency_model_ms_9_signs"] = float(np.median(clip_vals(name, lambda pc, r: r["t_model_ms"])))
        m["latency_features_ms"] = float(np.median(clip_vals(name, lambda pc, r: r["t_feat_ms"])))
        (res["dup_controls"] if name in dup_names else res["variants"])[name] = m

    n_err = sum(len(pc["errors"]) for pc in per_clip)
    results = {
        "experiment": cfg["experiment"], "config": cfg, "config_sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
        "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
        "data": {"clips": len(per_clip), "two_handed_clips": sum(pc["two_handed"] for pc in per_clip),
                 "clear_synthetic_errors": n_err, "wrong_sign_presentations": len(per_clip) * 8,
                 "sessions": sorted({sessions[pc["path"]] for pc in per_clip}),
                 "opened_roles": sorted({fold["role"][p] for p in guard.opened})},
        "thresholds": "bundle thresholds (fitted on S1 at natural speed), not refitted",
        "metrics": res,
    }
    deterministic = json.dumps({k: v for k, v in results.items()}, sort_keys=True,
                               default=lambda o: None).encode()
    # timing fields vary between runs; hash everything except latency
    stripped = json.loads(deterministic)
    for grp in ("variants", "dup_controls"):
        for m in stripped["metrics"][grp].values():
            m.pop("latency_model_ms_9_signs", None)
            m.pop("latency_features_ms", None)
    results["results_sha256_excluding_latency"] = hashlib.sha256(json.dumps(stripped, sort_keys=True).encode()).hexdigest()
    (out_dir / "exp0_results.json").write_text(json.dumps(results, indent=1, default=lambda o: None))
    (out_dir / "exp0_summary.md").write_text(summary_md(results))
    say(f"done in {time.time() - t_start:.0f} s; results sha256 (excl. latency) {results['results_sha256_excluding_latency'][:16]}")
    env = f"python {platform.python_version()}, numpy {np.__version__}, torch {torch.__version__}"
    (out_dir / "exp0_log.txt").write_text("\n".join([env, f"config sha256 {results['config_sha256']}",
                                                     f"git {results['git_commit']}"] + log) + "\n")


def _f(x, pct=True):
    if x is None or x.get("value") is None:
        return "n/a"
    v, (lo, hi) = x["value"], x["ci95"]
    return (f"{100 * v:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]" if pct else f"{v:+.2f} [{lo:+.2f}, {hi:+.2f}]")


def summary_md(R):
    V, D = R["metrics"]["variants"], R["metrics"]["dup_controls"]
    rows = list(V.items()) + list(D.items())
    L = [f"# Experiment 0: speed variants (diagnostic, no intervention)", "",
         f"{R['data']['clips']} clips from session(s) {R['data']['sessions']} (fold 5 validation); "
         f"{R['data']['clear_synthetic_errors']} clear synthetic errors; {R['data']['wrong_sign_presentations']} "
         "wrong-sign presentations. Thresholds: bundle (fitted on S1 at natural speed), not refitted. "
         "95% CIs: bootstrap over clips (one session -> within-session uncertainty only).", "",
         "## Correct clips: component flags and sign check (A0)", "",
         "| variant | frames | dom usable | false flag dom-hs | false flag dom-ori | any false flag | dom-hs decision changed | sign gate | gate minus x1.00 | wrong sign caught | AUROC own vs other |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, m in rows:
        L.append(f"| {n} | {m['mean_frames']:.1f} | {_f(m['dominant_usable'])} | {_f(m['false_flag:dominant.handshape'])} | "
                 f"{_f(m['false_flag:dominant.orientation'])} | {_f(m['any_false_flag'])} | "
                 f"{_f(m['decision_changed:dominant.handshape'])} | {_f(m['A0_sign_gate_correct'])} | "
                 f"{_f(m['A0_sign_gate_minus_x1'])} | {_f(m['A0_wrong_sign_caught'])} | {_f(m['A0_auroc_own_vs_other'], False)} |")
    L += ["", "## Sign-check diagnostics: mean change of the own-sign score vs each method's own x1.00 (threshold-free)", "",
          "| variant | A0 current | A1 velocity oracle (diagnostic only) | A2 movement masked | A3 rest trimmed | AUROC A0 / A1 / A2 / A3 |",
          "|---|---|---|---|---|---|"]
    for n, m in rows:
        L.append(f"| {n} | {_f(m['A0_match_score_change'], False)} | {_f(m.get('A1_match_score_change'), False)} | "
                 f"{_f(m['A2_match_score_change'], False)} | {_f(m['A3_match_score_change'], False)} | "
                 + " / ".join(_f(m.get(f'{d}_auroc_own_vs_other'), False).split(' [')[0] for d in ('A0', 'A1', 'A2', 'A3')) + " |")
    L += ["", "## Synthetic-error recall (TCN flag) and hints (H1)", "",
          "| variant | dom handshape | dom orientation | non-dom handshape | non-dom orientation | hint: correct-direction hint on flagged handshape errors | hint wrong-direction share | H1 hints firing on correct clips |",
          "|---|---|---|---|---|---|---|---|"]
    for n, m in V.items():
        L.append(f"| {n} | {_f(m['recall:dominant.handshape'])} | {_f(m['recall:dominant.orientation'])} | "
                 f"{_f(m['recall:nondominant.handshape'])} | {_f(m['recall:nondominant.orientation'])} | "
                 f"{_f(m['hint_recall_flagged_handshape_errors'])} | {_f(m['hint_wrong_direction_share'])} | "
                 f"{_f(m['H1_hint_fires_correct'])} |")
    L += ["", f"Latency (median per clip): features {V['x1.00']['latency_features_ms']:.0f} ms; model pass for 9 signs "
          f"{V['x1.00']['latency_model_ms_9_signs']:.0f} ms.", "",
          "A1 uses the KNOWN time map (oracle) and is a diagnostic, not a method. A1-A3 gate rates at the fixed "
          "threshold are in the JSON but not meaningful (score distributions shift)."]
    return "\n".join(L) + "\n"


BUNDLE_SIGNS = json.loads((ROOT / "configs" / "bundles" / "tcn_v3_bundle.json").read_text())["signs"]

if __name__ == "__main__":
    main()
