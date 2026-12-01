"""Evaluation metrics shared by the rule-based baseline and (later) DL-2."""

import numpy as np

from .synthetic import COMPONENTS  # noqa: E402  (single canonical order)


def binary_prf(y_true, y_pred):
    t = np.asarray(y_true, bool)
    p = np.asarray(y_pred, bool)
    tp, fp = int((t & p).sum()), int((~t & p).sum())
    fn, tn = int((t & ~p).sum()), int((~t & ~p).sum())
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    f1 = 2 * prec * rec / (prec + rec) if prec and rec else (0.0 if prec is not None and rec is not None else None)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": prec, "recall": rec, "f1": f1,
            "false_positive_rate": fp / (fp + tn) if fp + tn else None, "support": tp + fn}


def component_report(Y, P):
    """Y, P: (N, 4) 0/1 arrays (true labels, predictions)."""
    Y, P = np.asarray(Y, bool), np.asarray(P, bool)
    rep = {c: binary_prf(Y[:, k], P[:, k]) for k, c in enumerate(COMPONENTS)}
    f1s = [r["f1"] for r in rep.values() if r["f1"] is not None]
    rep["macro_f1"] = float(np.mean(f1s)) if f1s else None
    rep["exact_match"] = float((Y == P).all(axis=1).mean()) if len(Y) else None
    return rep


def error_category(y):
    k = int(np.sum(y))
    if k == 0:
        return "correct"
    if k > 1:
        return "multiple"
    return COMPONENTS[int(np.argmax(y))] + "_only"


def flag_matrix(Y, P):
    """Rows: true error category; columns: fraction of examples in which each
    component was flagged (plus 'none flagged'). The 'confusion matrix' for a
    multi-label component detector."""
    cats = ["correct"] + [f"{c}_only" for c in COMPONENTS] + ["multiple"]
    rows = {}
    Y, P = np.asarray(Y, bool), np.asarray(P, bool)
    for cat in cats:
        idx = [i for i in range(len(Y)) if error_category(Y[i]) == cat]
        if not idx:
            rows[cat] = {"n": 0}
            continue
        sub = P[idx]
        rows[cat] = {"n": len(idx), **{c: float(sub[:, k].mean()) for k, c in enumerate(COMPONENTS)},
                     "none_flagged": float((~sub.any(axis=1)).mean())}
    return rows


def severity_report(Y, P, S, score=None):
    """Detection rate per severity level for each component; Spearman rank
    correlation between severity (true errors only) and a continuous score."""
    from scipy.stats import spearmanr
    Y, P, S = np.asarray(Y, bool), np.asarray(P, bool), np.asarray(S, int)
    out = {}
    for k, c in enumerate(COMPONENTS):
        e = {}
        for lvl in sorted(set(S[Y[:, k], k].tolist())):
            m = Y[:, k] & (S[:, k] == lvl)
            e[f"severity_{lvl}"] = {"n": int(m.sum()), "detection_rate": float(P[m, k].mean())}
        if score is not None:
            sc = np.asarray(score, float)[:, k]
            m = Y[:, k] & np.isfinite(sc)
            if m.sum() >= 5 and len(set(S[m, k])) > 1:
                r = spearmanr(S[m, k], sc[m])
                e["spearman_severity_vs_score"] = float(r.correlation)
        out[c] = e
    return out


def localisation_report(true_steps, pred_steps):
    """Per-timestep localisation (lists of (L, 4) bool arrays, one per pair):
    frame-level precision/recall/F1 per component and mean IoU over pairs
    where the component is truly modified."""
    T = np.concatenate([np.asarray(t, bool) for t in true_steps])
    Pr = np.concatenate([np.asarray(p, bool) for p in pred_steps])
    out = {}
    for k, c in enumerate(COMPONENTS):
        ious = []
        for t, p in zip(true_steps, pred_steps):
            t, p = np.asarray(t, bool)[:, k], np.asarray(p, bool)[:, k]
            if t.any():
                ious.append((t & p).sum() / max((t | p).sum(), 1))
        out[c] = {**binary_prf(T[:, k], Pr[:, k]), "mean_iou": float(np.mean(ious)) if ious else None}
    return out


def grouped(keys, Y, P):
    out = {}
    keys = np.asarray(keys)
    for g in sorted(set(keys.tolist())):
        m = keys == g
        out[g] = {"n": int(m.sum()), **{c: binary_prf(np.asarray(Y)[m, k], np.asarray(P)[m, k])["f1"]
                                        for k, c in enumerate(COMPONENTS)}}
    return out
