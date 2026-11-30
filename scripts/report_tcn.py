#!/usr/bin/env python3
"""
Pool test-session results across folds and seeds and apply the feedback gates
(M5 step 5.5). NumPy only. Rules fixed before any test result was seen:

  * per seed, items from all folds of a scheme are pooled (each source clip is
    tested exactly once per seed);
  * point estimate = mean over seeds; 95% CI = bootstrap over SOURCE clips on
    the items of all seeds (a clip's samples from every seed resampled together);
  * a hand x component PASSES only if EVERY seed meets every gate
    (G1 false alarms <= 0.10, G2 precision >= 0.80 and recall (severity >= 2) >= 0.60,
    G4 ECE <= 0.10); G3 attribution (>= 0.80) is a system-level gate;
  * targets not calibrated in a fold (< 20 clear validation errors) are excluded
    from that fold and counted;
  * a PASS is labelled "validated on synthetic errors only"; real recordings (T3)
    have not been evaluated.

    python scripts/report_tcn.py --config tcn_v1 --scheme loso6
"""

import argparse
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from isl.model.evaluate import ASSESSED, GATES, auroc, cluster_ci, ece  # noqa: E402
from isl.synthesis_v2 import TARGETS  # noqa: E402

DIR = ROOT / "reports" / "tcn"


def load(config, scheme, d):
    runs = {}
    for p in glob.glob(str(d / f"{config}_{scheme}_fold*_seed*_test_items.npz")):
        fold, seed = re.search(r"fold(\d+)_seed(\w+?)_test", p).groups()
        fold = int(fold)
        with np.load(p, allow_pickle=False) as z:
            runs.setdefault(seed, {})[fold] = {k: z[k] for k in z.files}
    return runs


def concat(per_fold, keys):
    return {k: np.concatenate([per_fold[f][k] for f in sorted(per_fold)]) for k in keys}


ITEM_KEYS = ["p", "y", "w", "severity", "status", "source", "sign", "kind", "real"]


def has_scores(per_fold):
    """Newer evaluations store calibrated SCORES and score thresholds (no ties at p = 1.0)."""
    return all("s" in per_fold[f] for f in per_fold)


def concat_items(per_fold):
    D = concat(per_fold, ITEM_KEYS)
    D["prob"] = D["p"]
    if has_scores(per_fold):
        D["p"] = concat(per_fold, ["s"])["s"]           # flags, ranking and attribution on scores
    return D


def expand_tau(per_fold):
    key = "tau_hi_score" if has_scores(per_fold) else "tau_hi"
    return np.concatenate([np.repeat(per_fold[f][key][None], len(per_fold[f]["p"]), 0)
                           for f in sorted(per_fold)])


def target_counts(D, tau, i):
    """Per-item 0/1 vectors for one target (p NaN = not calibrated in that fold)."""
    p = D["p"][:, i]
    cal = np.isfinite(p)
    flag = cal & (p >= tau[:, i])
    used = cal & (D["w"][:, i] > 0)
    pos = used & (D["y"][:, i] == 1)
    real = cal & D["real"]
    return {"p": p, "cal": cal, "flag": flag, "used": used, "pos": pos, "real": real,
            "sev2": pos & (D["severity"][:, i] >= 1), "amb": cal & (D["status"][:, i] == "ambiguous")}


def seed_metrics(D, tau):
    out = {}
    for i in ASSESSED:
        c = target_counts(D, tau, i)
        f = c["flag"]
        m = {
            "G1_false_alarm": f[c["real"]].mean() if c["real"].any() else np.nan,
            "G2_precision": (f & c["pos"]).sum() / max((f & c["used"]).sum(), 1) if (f & c["used"]).any() else np.nan,
            "G2_recall_sev2plus": f[c["sev2"]].mean() if c["sev2"].any() else np.nan,
            "recall_all": f[c["pos"]].mean() if c["pos"].any() else np.nan,
            "G4_ece": ece(D["prob"][c["used"], i], D["y"][c["used"], i]) if c["used"].any() else np.nan,
            "auroc": auroc(c["p"][c["used"]], D["y"][c["used"], i]),
            "ambiguous_flag_rate": f[c["amb"]].mean() if c["amb"].any() else np.nan,
            "n_real_correct": int(c["real"].sum()), "n_clear": int(c["pos"].sum()),
            "n_sev2plus": int(c["sev2"].sum()), "n_ambiguous": int(c["amb"].sum()),
            "n_items_uncalibrated": int((~c["cal"]).sum()),
        }
        out[TARGETS[i]] = {k: (None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v))
                           for k, v in m.items()}
    # G3 attribution and any-component false alarm
    att, strict = [], []
    for k in np.flatnonzero(D["kind"] == "single"):
        true = [i for i in ASSESSED if D["status"][k, i] == "clear" and np.isfinite(D["p"][k, i])]
        if len(true) != 1:
            continue
        flags = [i for i in ASSESSED if np.isfinite(D["p"][k, i]) and D["p"][k, i] >= tau[k, i]]
        if flags:
            att.append(max(flags, key=lambda i: D["p"][k, i]) == true[0])
            strict.append(flags == true)
    anyfa = [any(np.isfinite(D["p"][k, i]) and D["p"][k, i] >= tau[k, i] for i in ASSESSED)
             for k in np.flatnonzero(D["real"])]
    out["_system"] = {"G3_attribution_top1": float(np.mean(att)) if att else None,
                      "G3_attribution_strict": float(np.mean(strict)) if strict else None,
                      "n_attribution": len(att),
                      "any_component_false_alarm_real_correct": float(np.mean(anyfa)) if anyfa else None,
                      "n_real_correct": len(anyfa)}
    return out


def pooled_ci(seeds_D, seeds_tau, i, kind):
    num, den, grp = [], [], []
    for D, tau in zip(seeds_D, seeds_tau):
        c = target_counts(D, tau, i)
        sel = {"G1_false_alarm": c["real"], "G2_recall_sev2plus": c["sev2"], "recall_all": c["pos"],
               "G2_precision": c["flag"] & c["used"], "ambiguous_flag_rate": c["amb"]}[kind]
        val = (c["flag"] & c["pos"]) if kind == "G2_precision" else c["flag"]
        num.append(val[sel])
        den.append(np.ones(sel.sum()))
        grp.append(D["source"][sel])
    return cluster_ci(np.concatenate(num), np.concatenate(den), np.concatenate(grp))


def sign_match(seeds):
    out = []
    for per_fold in seeds:
        keys = ["match_p", "match_y", "match_w", "match_real", "match_kind", "match_source"]
        M = concat(per_fold, keys)
        sc = has_scores(per_fold)
        if sc:
            M["match_p"] = concat(per_fold, ["match_s"])["match_s"]
        tau = np.concatenate([np.repeat(per_fold[f]["match_tau_score" if sc else "match_tau"], len(per_fold[f]["match_p"]))
                              for f in sorted(per_fold)])
        y, w, real = M["match_y"].astype(bool), M["match_w"] > 0, M["match_real"].astype(bool)
        k = M["match_kind"]
        r = {"auroc": auroc(M["match_p"][w], y[w]),
             "real_correct_rejected": float((M["match_p"][real & y] < tau[real & y]).mean()),
             "real_other_sign_accepted": float((M["match_p"][real & ~y] >= tau[real & ~y]).mean())}
        for cls, mask in (("own_sign", y), ("other_sign", ~y)):
            a = mask & w & np.isin(k, ["single", "positive"])
            r[f"artefact_auroc_{cls}"] = auroc(M["match_p"][a], k[a] == "single")
        # T1b component control
        sc, lab = [], []
        for f in sorted(per_fold):
            P, S, Dif, Dv = (per_fold[f][x] for x in ("t1b_p", "t1b_sign", "t1b_differs", "t1b_d"))
            for n, a in enumerate(S):
                for b in range(P.shape[1]):
                    for i in ASSESSED:
                        if b != a and np.isfinite(Dv[a, b, i]) and np.isfinite(P[n, b, i]):
                            sc.append(P[n, b, i])
                            lab.append(bool(Dif[a, b, i]))
        r["t1b_component_auroc_differs_vs_same"] = auroc(sc, lab)
        r["t1b_n_pairs"], r["t1b_n_differs"] = len(lab), int(np.sum(lab))
        out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="tcn_v1")
    ap.add_argument("--scheme", default="loso6")
    ap.add_argument("--dir", default=str(DIR))
    args = ap.parse_args()
    out_dir = Path(args.dir)
    cfg = json.loads((ROOT / "configs" / f"{args.config.split('_ens')[0]}.json").read_text())
    from isl.model.evaluate import assess_movement
    assess_movement(cfg.get("movement_mode") == "v3")       # tcn_v4: dominant movement is gated too
    runs = load(args.config, args.scheme, out_dir)
    seeds = sorted(runs)
    n_folds = {s: sorted(runs[s]) for s in seeds}
    seeds_D = [concat_items(runs[s]) for s in seeds]
    seeds_tau = [expand_tau(runs[s]) for s in seeds]
    per_seed = [seed_metrics(D, tau) for D, tau in zip(seeds_D, seeds_tau)]
    report = {"config": args.config, "scheme": args.scheme, "seeds": seeds, "folds_per_seed": n_folds,
              "gates": GATES, "targets": {}, "label_if_pass": "validated on synthetic errors only",
              "not_assessed": ["dominant.movement (measure failed its pre-declared check)",
                               "nondominant.movement (no data)"]}
    for i in ASSESSED:
        t = TARGETS[i]
        r = {}
        for k in ("G1_false_alarm", "G2_precision", "G2_recall_sev2plus", "recall_all", "G4_ece", "auroc",
                  "ambiguous_flag_rate", "n_real_correct", "n_clear", "n_sev2plus", "n_ambiguous",
                  "n_items_uncalibrated"):
            vals = [ps[t][k] for ps in per_seed]
            fin = [v for v in vals if v is not None]
            r[k] = {"mean": float(np.mean(fin)) if fin else None, "per_seed": vals}
            if k in ("G1_false_alarm", "G2_precision", "G2_recall_sev2plus", "recall_all", "ambiguous_flag_rate"):
                r[k]["ci95_clip_bootstrap"] = pooled_ci(seeds_D, seeds_tau, i, k)["ci95"]
        ok = lambda k, cmp, th: all(v is not None and cmp(v, th) for v in r[k]["per_seed"])  # noqa: E731
        r["gate"] = {"G1": ok("G1_false_alarm", np.less_equal, GATES["G1_false_alarm_max"]),
                     "G2_precision": ok("G2_precision", np.greater_equal, GATES["G2_precision_min"]),
                     "G2_recall": ok("G2_recall_sev2plus", np.greater_equal, GATES["G2_recall_min"]),
                     "G4": ok("G4_ece", np.less_equal, GATES["G4_ece_max"])}
        r["gate"]["PASS_component"] = all(r["gate"].values())
        report["targets"][t] = r
    sysm = [ps["_system"] for ps in per_seed]
    report["system"] = {k: {"mean": float(np.mean([s[k] for s in sysm if s[k] is not None])),
                            "per_seed": [s[k] for s in sysm]} for k in sysm[0]}
    report["system"]["G3_pass"] = all(s["G3_attribution_top1"] is not None
                                      and s["G3_attribution_top1"] >= GATES["G3_attribution_min"] for s in sysm)
    report["sign_match"] = sign_match([runs[s] for s in seeds])
    out = out_dir / f"{args.config}_{args.scheme}_report.json"
    out.write_text(json.dumps(report, indent=1))
    write_md(report, out.with_suffix(".md"))
    print(out.with_suffix(".md").read_text())


def _f(x, pct=True):
    return "n/a" if x is None else (f"{100 * x:.1f}%" if pct else f"{x:.3f}")


def write_md(r, path):
    L = [f"# TCN test results: {r['config']} / {r['scheme']}", "",
         f"Seeds {r['seeds']}; folds per seed {list(r['folds_per_seed'].values())[0]}. "
         "Point = mean over seeds; [95% CI] = bootstrap over source clips (all seeds). "
         "PASS requires every seed to meet every gate. A PASS means **validated on synthetic errors only**; "
         "real recordings (T3) are not yet evaluated.", "",
         "| hand.component | G1 false alarms (real correct) | G2 precision | G2 recall sev>=2 | recall all | ECE | AUROC | ambiguous flagged | n real / clear / sev>=2 / amb | gate |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for t, x in r["targets"].items():
        def cell(k, pct=True):
            ci = x[k].get("ci95_clip_bootstrap")
            s = _f(x[k]["mean"], pct)
            return s + (f" [{_f(ci[0], pct)}–{_f(ci[1], pct)}]" if ci and ci[0] is not None else "")
        n = "/".join(str(int(x[k]["mean"] or 0)) for k in ("n_real_correct", "n_clear", "n_sev2plus", "n_ambiguous"))
        g = "PASS" if x["gate"]["PASS_component"] else "fail (" + ", ".join(k for k, v in x["gate"].items()
                                                                          if not v and k != "PASS_component") + ")"
        L.append(f"| {t} | {cell('G1_false_alarm')} | {cell('G2_precision')} | {cell('G2_recall_sev2plus')} | "
                 f"{cell('recall_all')} | {_f(x['G4_ece']['mean'], False)} | {_f(x['auroc']['mean'], False)} | "
                 f"{cell('ambiguous_flag_rate')} | {n} | {g} |")
    s = r["system"]
    L += ["", f"- G3 attribution (top-1, single clear errors with >= 1 flag): {_f(s['G3_attribution_top1']['mean'])} "
          f"(per seed {[_f(v) for v in s['G3_attribution_top1']['per_seed']]}; n ≈ {int(s['n_attribution']['mean'])}); "
          f"strict (no other flag): {_f(s['G3_attribution_strict']['mean'])}; gate {'PASS' if s['G3_pass'] else 'fail'}",
          f"- Any assessed component flagged on a REAL correct clip: {_f(s['any_component_false_alarm_real_correct']['mean'])} "
          f"(n = {int(s['n_real_correct']['mean'])})",
          "- Not assessed: " + "; ".join(r["not_assessed"]), "", "## Sign match (per seed)", "",
          "| seed | AUROC | real correct rejected | real other sign accepted | artefact AUROC own / other (0.5 = no artefact) | T1b component AUROC differs vs same (n pairs) |",
          "|---|---|---|---|---|---|"]
    for sd, m in zip(r["seeds"], r["sign_match"]):
        L.append(f"| {sd} | {_f(m['auroc'], False)} | {_f(m['real_correct_rejected'])} | {_f(m['real_other_sign_accepted'])} | "
                 f"{_f(m['artefact_auroc_own_sign'], False)} / {_f(m['artefact_auroc_other_sign'], False)} | "
                 f"{_f(m['t1b_component_auroc_differs_vs_same'], False)} ({m['t1b_n_pairs']}) |")
    path.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
