#!/usr/bin/env python3
"""Descriptive diagnostics of the M5 test results (no decisions made from them):
false alarms by test session and sign, composition of precision false positives,
secondary metrics, threshold rules. Run from the project root:
    PYTHONPATH=. python scripts/diagnose_tcn_results.py
"""
import json, glob, numpy as np, collections, csv
from isl.synthesis_v2 import TARGETS
from isl.model.evaluate import ASSESSED
sess = {r["file_path"]: r["session_id"] for r in csv.DictReader(open("reports/recording_sessions.csv"))}
signs = json.load(open("checkpoints/tcn_v1/loso6/fold0/seed0/run.json"))["signs"]


def L(p):
    with np.load(p) as z:
        return {k: z[k] for k in z.files}


for i in (4, 7):
    for s in range(3):
        fl = pos = 0
        for p in glob.glob(f"reports/tcn/tcn_v1_merged5_fold*_seed{s}_test_items.npz"):
            z = L(p); P = z["p"][:, i]; u = np.isfinite(P) & (z["w"][:, i] > 0); f = u & (P >= z["tau_hi"][i])
            fl += f.sum(); pos += (f & (z["y"][:, i] == 1)).sum()
        print("merged5", TARGETS[i], "seed", s, "flagged", fl, "true", pos, "precision", round(pos / max(fl, 1), 3))
fa_sess = collections.defaultdict(collections.Counter); fa_sign = collections.defaultdict(collections.Counter)
fpk = collections.defaultdict(collections.Counter)
for p in sorted(glob.glob("reports/tcn/tcn_v1_loso6_fold*_seed*_test_items.npz")):
    z = L(p); st = z["status"].astype(str)
    for i in ASSESSED:
        P = z["p"][:, i]; tau = z["tau_hi"][i]
        if not np.isfinite(tau):
            continue
        flag = np.isfinite(P) & (P >= tau)
        for k in np.flatnonzero(z["real"]):
            ss = sess[str(z["source"][k])]; fa_sess[TARGETS[i]][(ss, "n")] += 1; fa_sess[TARGETS[i]][(ss, "fa")] += int(flag[k])
            sg = signs[int(z["sign"][k])]; fa_sign[sg]["n"] += 1; fa_sign[sg]["fa"] += int(flag[k])
        fp = flag & (z["w"][:, i] > 0) & (z["y"][:, i] == 0)
        for k in np.flatnonzero(fp):
            kind = str(z["kind"][k])
            if kind == "single":
                pert = [TARGETS[j] for j in range(8) if st[k, j] in ("clear", "ambiguous", "unmeasured")]
                if not pert:
                    lab = "single: movement error (not assessed)"
                elif pert[0].split(".")[0] != TARGETS[i].split(".")[0]:
                    lab = "single: error on OTHER hand"
                else:
                    lab = "single: same hand, " + pert[0].split(".")[1]
            elif kind == "positive":
                lab = "correct: " + ("real" if z["real"][k] else "time-warped")
            else:
                lab = "multi"
            fpk[TARGETS[i]][lab] += 1
print("\nG1 false alarms on REAL correct clips by test session (loso6, 3 seeds pooled; flagged/n):")
for t, c in fa_sess.items():
    print(f"  {t:24s}", "  ".join(f"{s}:{c[(s, 'fa')]}/{c[(s, 'n')]}" for s in ("S1", "S2", "S3", "S4", "S5", "S6")))
print("by sign (all 6 targets summed):", {s: f"{c['fa']}/{c['n']}" for s, c in fa_sign.items()})
print("\ncomposition of precision false positives (loso6):")
for t, c in fpk.items():
    tot = sum(c.values()); print(f"  {t:24s} total {tot}:", {k: f"{v} ({100 * v / tot:.0f}%)" for k, v in c.most_common()})
ex = collections.defaultdict(list); rules = collections.Counter()
for p in glob.glob("reports/tcn/tcn_v1_loso6_fold*_seed*_test.json"):
    r = json.load(open(p))
    for t, m in r["components"].items():
        if not isinstance(m, dict) or "calibrated" not in m:
            continue
        if m["calibrated"]:
            for k in ("localisation_peak_in_changed_frames", "severity_spearman", "error_type_accuracy"):
                if m.get(k) is not None:
                    ex[(t, k)].append(m[k])
            rules[(t, m["threshold_rule"])] += 1
        else:
            rules[(t, "UNCALIBRATED")] += 1
    ex[("sign", "9x9 confusion accuracy")].append(r["sign_confusion"]["accuracy"])
print()
for k, v in sorted(ex.items()):
    print(k, "mean %.3f [min %.3f, max %.3f] runs=%d" % (np.mean(v), np.min(v), np.max(v), len(v)))
print(dict(rules))


# --- are synthetic false positives repeats of a clip-level false alarm? ---
c = collections.Counter()  # noqa
for p in sorted(glob.glob("reports/tcn/tcn_v1_loso6_fold*_seed*_test_items.npz")):
    with np.load(p) as z:
        z = {k: z[k] for k in z.files}
    for i in ASSESSED:
        tau = z["tau_hi"][i]
        if not np.isfinite(tau):
            continue
        P = z["p"][:, i]
        flag = np.isfinite(P) & (P >= tau)
        src_flag = {str(z["source"][k]): bool(flag[k]) for k in np.flatnonzero(z["real"])}
        fp = flag & (z["w"][:, i] > 0) & (z["y"][:, i] == 0) & ~z["real"]
        for k in np.flatnonzero(fp):
            c[(TARGETS[i], src_flag[str(z["source"][k])])] += 1
for i in ASSESSED:
    t = TARGETS[i]; a, b = c[(t, True)], c[(t, False)]
    print(f"{t:24s} synthetic false positives whose source REAL clip is also flagged: {a}/{a+b} ({100*a/max(a+b,1):.0f}%)")
