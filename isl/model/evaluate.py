"""
Calibration, thresholds and metrics for the feedback TCN (M5 steps 5.3/5.5).
Definitions are fixed here BEFORE test results are seen (docs/TCN_DESIGN.md
section 7, gates approved 2026-11-20).

Calibration (fitted on the VALIDATION session of the fold only):
  * temperature per target (clip head) and for the sign-match head: grid
    search minimising NLL on validation items with weight > 0;
  * tau_hi ("error") per target: the smallest threshold whose false-alarm
    rate on validation CORRECT samples (kind "positive", own sign) is <= 5%
    and whose precision on validation clear errors is >= 0.80; if no such
    threshold exists, the false-alarm condition alone;
  * tau_lo ("OK" below): 5th percentile of calibrated p over validation clear
    errors (at most 5% of clear errors would be called OK); clipped to tau_hi;
    between tau_lo and tau_hi = "uncertain";
  * a target with < MIN_VAL_POS clear validation errors is NOT calibrated in
    that fold: it is excluded from that fold's test metrics and reported as such;
  * sign match: tau_match = 5th percentile of calibrated p over validation real
    correct clips presented as their own sign (<= 5% rejected).

Gate metrics on the TEST session, per assessed target (movement excluded):
  G1 false alarms  share of REAL correct clips (tag "none", own sign) with p >= tau_hi
  G2 precision, recall  on clear errors vs label-0 items (own sign); the gate's
                   recall uses severity >= 2 (moderate/severe)
  G3 attribution   among single clear errors with >= 1 flagged target: share whose
                   highest-p flagged target is the true one (strict variant: no
                   other target flagged, also reported)
  G4 ECE           10 equal-width bins of calibrated p, used items (weight > 0)
95% CIs: bootstrap over SOURCE clips (samples of one clip are resampled together).
"""

import numpy as np

from ..synthesis_v2 import TARGETS

MIN_VAL_POS = 20
FA_VAL_MAX, PREC_VAL_MIN = 0.05, 0.80
GATES = {"G1_false_alarm_max": 0.10, "G2_precision_min": 0.80, "G2_recall_min": 0.60,
         "G3_attribution_min": 0.80, "G4_ece_max": 0.10}
ASSESSED = [i for i, t in enumerate(TARGETS) if not t.endswith("movement")]
DOMINANT_MOVEMENT = TARGETS.index("dominant.movement")


def assess_movement(enabled):
    """tcn_v4 (movement_mode "v3"): add dominant.movement to the assessed
    targets IN PLACE (every module that imported ASSESSED sees it)."""
    if enabled and DOMINANT_MOVEMENT not in ASSESSED:
        ASSESSED.append(DOMINANT_MOVEMENT)
        ASSESSED.sort()
TEMPS = np.exp(np.linspace(np.log(0.25), np.log(8.0), 61))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def fit_temperature(logits, y):
    if len(y) == 0:
        return 1.0
    best, bt = np.inf, 1.0
    for t in TEMPS:
        p = np.clip(sigmoid(logits / t), 1e-7, 1 - 1e-7)
        nll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        if nll < best:
            best, bt = nll, t
    return float(bt)


def _platt_nll(a, b, z, t):
    s = a * z + b
    return float(np.sum(np.logaddexp(0, s) - t * s))      # stable cross-entropy with soft targets t


def fit_platt(logits, y, iters=100):
    """Robust Platt scaling p = sigmoid(a*z + b) (Platt 1999; Lin, Lin & Weng 2007):
      * Platt's smoothed targets t+ = (N+ + 1)/(N+ + 2), t- = 1/(N- + 2), so the
        fit cannot diverge on (nearly) separable validation data;
      * z standardised before fitting (conditioning), mapped back afterwards;
      * Newton steps with backtracking line search (the loss never increases);
      * the slope must be POSITIVE (calibration must not reverse the ranking);
        otherwise None is returned and the caller falls back to temperature.
    The earlier plain-Newton version diverged (slopes ~1e6-1e7, some negative)."""
    z, y = np.asarray(logits, float), np.asarray(y, float)
    if len(y) == 0 or y.min() == y.max():
        return None
    npos, nneg = y.sum(), (1 - y).sum()
    t = np.where(y > 0, (npos + 1) / (npos + 2), 1 / (nneg + 2))
    mu, sd = z.mean(), z.std() + 1e-12
    x = (z - mu) / sd
    a, b = 1.0, float(np.log((npos + 1) / (nneg + 1)))          # start: prior log-odds
    f = _platt_nll(a, b, x, t)
    for _ in range(iters):
        p = sigmoid(a * x + b)
        g = np.array([np.sum((p - t) * x), np.sum(p - t)])
        w = p * (1 - p) + 1e-12
        H = np.array([[np.sum(w * x * x), np.sum(w * x)], [np.sum(w * x), np.sum(w)]]) + 1e-9 * np.eye(2)
        step = np.linalg.solve(H, g)
        lam = 1.0
        while lam > 1e-8:
            a2, b2 = a - lam * step[0], b - lam * step[1]
            f2 = _platt_nll(a2, b2, x, t)
            if f2 <= f:                                  # loss must not increase
                break
            lam /= 2
        a, b, f_old, f = a2, b2, f, f2
        if abs(f_old - f) < 1e-10 * max(1.0, abs(f)):
            break
    if not a > 0:
        return None
    return float(a / sd), float(b - a * mu / sd)               # back to the original logit scale


def _score(z, c):
    """Calibrated score (logit scale) for one calibration record. Thresholds
    are compared on this scale: probabilities can round to exactly 1.0 and tie."""
    if c.get("method") == "platt":
        return c["a"] * np.asarray(z, float) + c["b"]
    return np.asarray(z, float) / c["temperature"]


def _apply(z, c):
    """Calibrated probability for one target's calibration record."""
    return sigmoid(_score(z, c))


def auroc(scores, labels):
    scores, labels = np.asarray(scores, float), np.asarray(labels, bool)
    npos, nneg = labels.sum(), (~labels).sum()
    if npos == 0 or nneg == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    s = scores[order]
    i = 0
    while i < len(s):                       # average ranks for ties
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[labels].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def auprc(scores, labels):
    scores, labels = np.asarray(scores, float), np.asarray(labels, bool)
    if labels.sum() == 0:
        return None
    o = np.argsort(-scores)
    tp = np.cumsum(labels[o])
    prec = tp / np.arange(1, len(o) + 1)
    return float(np.sum(prec[labels[o]]) / labels.sum())


def ece(p, y, bins=10):
    p, y = np.asarray(p, float), np.asarray(y, float)
    if not len(p):
        return None
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def cluster_ci(num, den, groups, n_boot=2000, seed=0):
    """Ratio sum(num)/sum(den) with a bootstrap CI over groups (source clips)."""
    num, den, groups = np.asarray(num, float), np.asarray(den, float), np.asarray(groups)
    if den.sum() == 0:
        return {"value": None, "ci95": [None, None], "n": 0, "n_clips": 0}
    ug, inv = np.unique(groups, return_inverse=True)
    gn, gd = np.bincount(inv, num, len(ug)), np.bincount(inv, den, len(ug))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        k = rng.integers(0, len(ug), len(ug))
        d = gd[k].sum()
        if d > 0:
            boots.append(gn[k].sum() / d)
    return {"value": float(gn.sum() / gd.sum()), "ci95": [float(np.percentile(boots, 2.5)),
                                                         float(np.percentile(boots, 97.5))],
            "n": int(den.sum()), "n_clips": int((gd > 0).sum())}


# ----------------------------------------------------------------------------
# calibration on validation
# ----------------------------------------------------------------------------

def _own(items, pres):
    return np.array([p["target_sign"] == it["sign"] for it, p in zip(items, pres)])


def calibrate(val_items, val_pres, val_pred, method="temperature"):
    """Calibration maps and thresholds from validation predictions (own-sign
    presentations for component heads; own + mismatch for sign match).
    method: "temperature" (tcn_v1 as pre-declared) or "platt" (tcn_v2)."""
    n = len(val_items)                 # presentations: first n own sign, rest mismatch
    logits = val_pred["clip"][:n]
    W = np.stack([it["w"] for it in val_items])
    Y = np.stack([it["y"] for it in val_items])
    correct = np.array([it["kind"] == "positive" for it in val_items])
    cal = {"targets": {}}
    for i in ASSESSED:
        t = TARGETS[i]
        used = W[:, i] > 0
        n_pos = int((used & (Y[:, i] == 1)).sum())
        if n_pos < MIN_VAL_POS:
            cal["targets"][t] = {"calibrated": False, "n_val_clear": n_pos}
            continue
        fitted = fit_platt(logits[used, i], Y[used, i]) if method == "platt" else None
        if fitted is not None:
            cmap = {"method": "platt", "a": fitted[0], "b": fitted[1]}
        else:                                       # temperature (v1), or Platt not monotone -> fallback
            if method == "platt":
                print(f"   Platt slope not positive for {t}: temperature fallback")
            cmap = {"method": "temperature", "temperature": fit_temperature(logits[used, i], Y[used, i])}
            if method == "platt":
                cmap["platt_fallback"] = True
        p = _score(logits[:, i], cmap)                 # threshold search on the score scale (no ties at p = 1.0)
        pos = used & (Y[:, i] == 1)
        neg = used & (Y[:, i] == 0)
        tau_hi, rule = None, "fa+precision"
        # candidates ascend; +inf = "never flag"
        cands = np.r_[np.unique(p[used]), np.inf]
        for c in cands:
            fa = (p[correct] >= c).mean() if correct.any() else 0.0
            flagged = used & (p >= c)
            prec = (pos & flagged).sum() / max(flagged.sum(), 1)
            if fa <= FA_VAL_MAX and prec >= PREC_VAL_MIN:
                tau_hi = float(c)
                break
        if tau_hi is None:
            tau_hi = float(next(c for c in cands if (p[correct] >= c).mean() <= FA_VAL_MAX))
            rule = "fa_only" if np.isfinite(tau_hi) else "no_threshold"   # no_threshold: never flags
        tau_lo = float(min(np.percentile(p[pos], 5), tau_hi))
        cal["targets"][t] = {"calibrated": True, **cmap, "tau_hi_score": tau_hi, "tau_lo_score": tau_lo,
                             "tau_hi": float(sigmoid(tau_hi)), "tau_lo": float(sigmoid(tau_lo)),
                             "rule": rule, "n_val_clear": n_pos, "n_val_negative": int(neg.sum())}
    # sign match
    m_logit = val_pred["match"]
    m_y = np.array([p["match"] for p in val_pres])
    m_w = np.array([p["match_w"] for p in val_pres]) > 0
    fitted = fit_platt(m_logit[m_w], m_y[m_w]) if method == "platt" else None
    if fitted is not None:
        mmap = {"method": "platt", "a": fitted[0], "b": fitted[1]}
    else:
        mmap = {"method": "temperature", "temperature": fit_temperature(m_logit[m_w], m_y[m_w]),
                **({"platt_fallback": True} if method == "platt" else {})}
    real_own = np.array([it["real"] for it in val_items])
    sm = _score(m_logit[:n], mmap)
    tau_s = float(np.percentile(sm[real_own], 5))
    cal["match"] = {**mmap, "tau_score": tau_s, "tau": float(sigmoid(tau_s)), "n_val_real": int(real_own.sum())}
    return cal


def calibrated_score(pred_clip, cal):
    """(N, 8) calibrated scores (logit scale); NaN for targets not calibrated."""
    S = np.full(pred_clip.shape, np.nan)
    for i, t in enumerate(TARGETS):
        c = cal["targets"].get(t)
        if c and c["calibrated"]:
            S[:, i] = _score(pred_clip[:, i], c)
    return S


def calibrated_p(pred_clip, cal):
    """(N, 8) calibrated probabilities; NaN for targets not calibrated."""
    P = np.full(pred_clip.shape, np.nan)
    for i, t in enumerate(TARGETS):
        c = cal["targets"].get(t)
        if c and c["calibrated"]:
            P[:, i] = _apply(pred_clip[:, i], c)
    return P


def decision(score, c):
    """'error' / 'uncertain' / 'ok' for one calibrated SCORE (logit scale)."""
    return "error" if score >= c["tau_hi_score"] else "ok" if score < c["tau_lo_score"] else "uncertain"


# ----------------------------------------------------------------------------
# metrics on an evaluation split
# ----------------------------------------------------------------------------

def component_metrics(items, pred, cal):
    """Per-target metrics on own-sign presentations of `items` (first len(items) rows of pred)."""
    n = len(items)
    S = calibrated_score(pred["clip"][:n], cal)      # flags compared on the score scale
    P = sigmoid(S)                                   # probabilities for ECE
    W = np.stack([it["w"] for it in items])
    Y = np.stack([it["y"] for it in items])
    sev = np.stack([it["severity"] for it in items])
    status = np.array([it["status"] for it in items])
    src = np.array([it["source"] for it in items])
    real = np.array([it["real"] for it in items])
    single = np.array([it["kind"] == "single" for it in items])
    out = {}
    for i in ASSESSED:
        t = TARGETS[i]
        c = cal["targets"][t]
        if not c["calibrated"]:
            out[t] = {"calibrated": False, "n_val_clear": c["n_val_clear"]}
            continue
        p = P[:, i]
        sc = S[:, i]
        flag = sc >= c["tau_hi_score"]
        used = W[:, i] > 0
        pos = used & (Y[:, i] == 1)
        neg = used & (Y[:, i] == 0)
        amb = status[:, i] == "ambiguous"
        r = {"calibrated": True, "tau_hi": c["tau_hi"], "tau_lo": c["tau_lo"], "threshold_rule": c["rule"]}
        r["G1_false_alarm_real_correct"] = cluster_ci(flag[real], np.ones(real.sum()), src[real])
        dec = [decision(x, c) for x in sc[real]]
        r["real_correct_decisions"] = {k: int(dec.count(k)) for k in ("ok", "uncertain", "error")}
        r["G2_precision"] = cluster_ci((flag & pos)[flag & used], np.ones((flag & used).sum()), src[flag & used])
        r["recall_all_severities"] = cluster_ci(flag[pos], np.ones(pos.sum()), src[pos])
        mod = pos & (sev[:, i] >= 1)            # ordinal 1,2 = moderate, severe
        r["G2_recall_sev2plus"] = cluster_ci(flag[mod], np.ones(mod.sum()), src[mod])
        r["G4_ece"] = ece(p[used], Y[used, i])
        r["auroc"] = auroc(sc[used], Y[used, i])
        r["auprc"] = auprc(sc[used], Y[used, i])
        r["n_clear_errors"], r["n_negatives"] = int(pos.sum()), int(neg.sum())
        r["ambiguous_flag_rate"] = cluster_ci(flag[amb], np.ones(amb.sum()), src[amb])
        # localisation: peak frame of the frame head inside the changed frames (detected clear errors)
        hits = []
        for k in np.flatnonzero(pos & flag):
            fy = items[k]["frame_y"][:, i]
            if fy.any():
                hits.append(bool(fy[int(np.argmax(pred["frame"][k][i]))]))
        r["localisation_peak_in_changed_frames"] = float(np.mean(hits)) if hits else None
        r["n_localisation"] = len(hits)
        # severity (Spearman) and error type on clear errors
        if pos.sum() >= 5:
            es = sigmoid(pred["severity"][:n][pos, i]).sum(1)
            r["severity_spearman"] = _spearman(es, sev[pos, i])
            et = pred["error_type"][t][:n][pos].argmax(1)
            true_et = np.array([it["error_type"][i] for it in items])[pos]
            r["error_type_accuracy"] = float((et == true_et).mean())
        out[t] = r
    # G3 attribution on single clear errors
    att, strict, grp = [], [], []
    for k in np.flatnonzero(single):
        i_true = [i for i in ASSESSED if items[k]["status"][i] == "clear"]
        if len(i_true) != 1 or not cal["targets"][TARGETS[i_true[0]]]["calibrated"]:
            continue
        flags = [i for i in ASSESSED if cal["targets"][TARGETS[i]]["calibrated"]
                 and S[k, i] >= cal["targets"][TARGETS[i]]["tau_hi_score"]]
        if not flags:
            continue
        top = max(flags, key=lambda i: S[k, i])
        att.append(top == i_true[0])
        strict.append(flags == i_true)
        grp.append(src[k])
    out["G3_attribution_top1"] = cluster_ci(att, np.ones(len(att)), grp)
    out["G3_attribution_strict"] = cluster_ci(strict, np.ones(len(strict)), grp)
    # what a learner with a correct sign experiences: any assessed target flagged
    anyflag = [any(S[k, i] >= cal["targets"][TARGETS[i]]["tau_hi_score"] for i in ASSESSED
                   if cal["targets"][TARGETS[i]]["calibrated"]) for k in np.flatnonzero(real)]
    out["any_component_false_alarm_real_correct"] = cluster_ci(anyflag, np.ones(len(anyflag)), src[real])
    return out


def _spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def sign_match_metrics(items, pres, pred, cal, n_signs):
    """Sign match on own + mismatch presentations, plus the artefact control."""
    pm = _score(pred["match"], cal["match"])          # score scale
    y = np.array([p["match"] for p in pres]).astype(bool)
    w = np.array([p["match_w"] for p in pres]) > 0
    src = np.array([p["source"] for p in pres])
    real = np.array([p["real"] for p in pres])
    kind = np.array([p["kind"] for p in pres])
    tau = cal["match"]["tau_score"]
    out = {"auroc": auroc(pm[w], y[w]), "tau": cal["match"]["tau"]}
    ro = real & y
    out["real_correct_rejected"] = cluster_ci(pm[ro] < tau, np.ones(ro.sum()), src[ro])
    rm = real & ~y
    out["real_other_sign_accepted"] = cluster_ci(pm[rm] >= tau, np.ones(rm.sum()), src[rm])
    # artefact control: within a class, perturbed (single) vs unperturbed (positive) should not separate
    for cls, mask in (("own_sign", y), ("other_sign", ~y)):
        a = mask & w & np.isin(kind, ["single", "positive"])
        out[f"artefact_auroc_{cls}"] = auroc(pm[a], kind[a] == "single")
    return out


def sign_confusion(model_predict_fn, real_items, n_signs):
    """9x9 confusion of real correct clips: each presented as every sign,
    predicted sign = argmax of the match logit."""
    C = np.zeros((n_signs, n_signs), int)
    for it in real_items:
        logits = model_predict_fn(it)
        C[it["sign"], int(np.argmax(logits))] += 1
    return C


# ----------------------------------------------------------------------------
# T1b: do component heads compare against the TARGET sign? (artefact control)
# ----------------------------------------------------------------------------

DIFFERS_D = 1.0        # pre-declared: mean |Cohen's d| over a group's features >= 1.0


def clip_descriptor(X, M, seg_labels):
    """Per feature group: median of the (normalised) features over valid frames
    inside the dominant hand's active range (hold/move frames). {group: (d,) or None}."""
    from ..features_v2 import MASK_NAMES_V2, group_slices
    act = np.isin(np.asarray(seg_labels), ["hold", "move"])
    out = {}
    for g, sl in group_slices():
        rows = act & M[:, g]
        out[MASK_NAMES_V2[g]] = np.median(X[rows][:, sl], axis=0) if rows.sum() >= 3 else None
    return out


def sign_difference_labels(train_desc, n_signs):
    """train_desc: list of (sign, descriptor) for REAL TRAINING clips.
    Returns differs (n_signs, n_signs, 8) bool and d (same shape, NaN = unknown):
    target t "really differs" between signs a and b if the mean |Cohen's d|
    over its features >= DIFFERS_D."""
    d = np.full((n_signs, n_signs, len(TARGETS)), np.nan)
    for i in ASSESSED:
        t = TARGETS[i]
        per = {s: np.array([D[t] for sg, D in train_desc if sg == s and D[t] is not None]) for s in range(n_signs)}
        for a in range(n_signs):
            for b in range(n_signs):
                A, B = per[a], per[b]
                if a == b or len(A) < 3 or len(B) < 3:
                    continue
                sd = np.sqrt((A.var(0, ddof=1) + B.var(0, ddof=1)) / 2) + 1e-6
                d[a, b, i] = float(np.mean(np.abs(A.mean(0) - B.mean(0)) / sd))
    return d >= DIFFERS_D, d
