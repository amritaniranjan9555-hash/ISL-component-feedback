"""
Fold-aware training data for the TCN (M5 step 5.1). Design: docs/TCN_DESIGN.md
sections 2, 5 and 6.

Sources, all re-used and unchanged:
  synthetic bundles   isl.synthesis_v2.load_bundle   (dl2_data/synth_v2/<sign>/<clip>.npz)
  label quality       isl.synthesis_v2.label_status  (2x natural-variation rule)
  per-fold spreads    dl2_data/synth_v2/spreads_<scheme>.json (fitted on TRAINING clips)
  folds               configs/folds_<scheme>.json    (session = signer proxy)
  scaler              isl.folds.fit_scaler

Leakage rules implemented here (and tested in tests/test_model_data.py):
  * a sample's split = the split of its SOURCE clip's session in that fold;
  * the scaler is fitted on the untouched ("none") samples of TRAINING clips only;
  * label quality uses the spreads of THIS fold (fitted on its training clips),
    also for validation and test samples;
  * augmentation is applied by the training loader only.

Loss weights per sample and target (role.component, 8 slots):
  negative (not perturbed)          y=0, w=1
  perturbed, status clear           y=1, w=1   (+ frame, severity, error-type targets)
  perturbed, ambiguous/unmeasured   w=0        (neither error nor correct)
  movement targets                  w=0 while MOVEMENT_MODE == "off"  (measure failed
                                    its pre-declared check, docs/TCN_DESIGN.md results log)
  nondominant.movement              w=0 always (no such errors generated)
"""

import glob
import json
from pathlib import Path

import numpy as np

from ..features_v2 import FEATURE_NAMES_V2, N_FEATURES, group_slices
from ..folds import fit_scaler, load_folds
from ..landmarks_io import DL2_ROOT, PROJECT_DIR
from ..synthesis_v2 import CATALOGUE, COMPONENTS, TARGETS, label_status, load_bundle

BUNDLE_ROOT = DL2_ROOT / "synth_v2"
NATURAL_ROOT = DL2_ROOT / "synth_v2_natural"
NATURAL_MAX_EFFECT = 1.0      # a "natural" variant counts as correct only below 1x natural spread
MOVEMENT_MODES = ("off", "v3")     # "v3": labels from the accepted DTW measure (isl/movement_dtw.py)
ERROR_TYPES = {c: [t for t, _ in CATALOGUE[c]] for c in COMPONENTS}
MOVEMENT_COLS = [i for i, n in enumerate(FEATURE_NAMES_V2) if ".movement." in n]   # velocities (sw/s)


# ----------------------------------------------------------------------------
# loading
# ----------------------------------------------------------------------------

def load_clips(root=BUNDLE_ROOT):
    """All bundles -> list of clips {path, sign, session, samples} (sorted, deterministic)."""
    clips = []
    for p in sorted(glob.glob(str(Path(root) / "*" / "*.npz"))):
        samples, info = load_bundle(p)
        clips.append({"path": str(info["source_path"]), "sign": str(info["sign_name"]),
                      "session": str(info["session"]), "bundle": p, "samples": samples})
    return clips


def sign_list(clips):
    return sorted({c["sign"] for c in clips})


# ----------------------------------------------------------------------------
# targets
# ----------------------------------------------------------------------------

def targets_for(sample, spreads, movement_mode="off", movement_status=None):
    """Training targets and loss weights for one sample (see module docstring).
    movement_mode "v3": dominant.movement uses `movement_status` (from
    movement_v3_status: clear / ambiguous / unmeasured for a perturbed
    movement; negative otherwise). nondominant.movement stays excluded."""
    if movement_mode not in MOVEMENT_MODES:
        raise ValueError(movement_mode)
    meta = sample["meta"]
    status = label_status(meta, spreads)
    if movement_mode == "v3":
        status["dominant.movement"] = {"effect": None, "status": movement_status or "negative"}
    by_target = {f"{s['role']}.{s['component']}": s for s in meta["specs"]}
    n = len(TARGETS)
    y, w = np.zeros(n, np.float32), np.zeros(n, np.float32)
    sev, sev_w = np.zeros(n, np.int64), np.zeros(n, np.float32)
    etype = np.full(n, -1, np.int64)
    st = []
    for i, t in enumerate(TARGETS):
        s = status[t]["status"]
        comp = t.split(".")[1]
        if comp == "movement" and (movement_mode == "off" or t.startswith("nondominant")):
            s = "excluded"                       # MOVEMENT_MODE "off" (and nondominant: no data)
        elif s == "negative":
            w[i] = 1.0
        elif s == "clear":
            y[i], w[i] = 1.0, 1.0
            sev[i], sev_w[i] = sample["severity"][i] - 1, 1.0       # ordinal 0..2
            etype[i] = ERROR_TYPES[comp].index(by_target[t]["type"])
        st.append(s)
    frame_y = (sample["modified"] & (y > 0)[None, :]).astype(np.float32)
    return {"y": y, "w": w, "severity": sev, "severity_w": sev_w, "error_type": etype,
            "frame_y": frame_y, "status": st}


# ----------------------------------------------------------------------------
# one fold
# ----------------------------------------------------------------------------

def normalise(X, scaler):
    """z-score with a training scaler; missing -> 0 (the masks carry missingness)."""
    Z = (X - scaler["mean"]) / scaler["std"]
    return np.nan_to_num(Z, nan=0.0).astype(np.float32)


def natural_items(natural_clips, role, spreads, fold, signs, scaler, movement_mode="off"):
    """tcn_v2: correct-labelled "natural variation" samples of TRAINING clips
    whose measured effect is < NATURAL_MAX_EFFECT x this fold's natural spread
    on every assessed (non-movement) component. Returns (items, counts)."""
    out, counts = [], {"accepted": 0, "rejected_effect": 0, "unmeasured": 0}
    for c in natural_clips:
        if role[c["path"]] != "train":
            continue                                   # augmentation: training clips only
        sp = spreads[c["sign"]][str(fold)]
        for s in c["samples"]:
            if s["meta"]["kind"] != "natural":
                continue
            st = label_status(s["meta"], sp)
            eff = [v["effect"] for t, v in st.items() if not t.endswith("movement") and v["effect"] is not None]
            if not eff:
                counts["unmeasured"] += 1
                continue
            if max(eff) >= NATURAL_MAX_EFFECT:
                counts["rejected_effect"] += 1
                continue
            counts["accepted"] += 1
            mv_on = lambda t: movement_mode == "v3" and t == "dominant.movement"  # noqa: E731
            w = np.array([0.0 if t.endswith("movement") and not mv_on(t) else 1.0 for t in TARGETS], np.float32)
            n = len(TARGETS)
            out.append({"X": normalise(s["X"], scaler), "M": s["M"].astype(bool),
                        "frame_y": np.zeros((len(s["X"]), n), np.float32), "y": np.zeros(n, np.float32), "w": w,
                        "severity": np.zeros(n, np.int64), "severity_w": np.zeros(n, np.float32),
                        "error_type": np.full(n, -1, np.int64),
                        "status": ["excluded" if t.endswith("movement") and not mv_on(t) else "negative"
                                   for t in TARGETS],
                        "sign": signs.index(c["sign"]), "source": c["path"], "session": c["session"],
                        "kind": "natural", "tag": s["meta"]["tag"], "real": False})
    return out, counts


def movement_v3_status(clips, role):
    """{(clip path, sample index): status} of dominant.movement for every
    sample with a dominant movement perturbation, by movement measure v3
    (effect vs its own source; >= 2 clear, < 2 ambiguous, None unmeasured).
    Alignment scale and spreads: this fold's TRAINING clips only."""
    from .. import movement_dtw as mv
    src = {c["path"]: next(s for s in c["samples"] if s["meta"]["tag"] == "none") for c in clips}
    train = [c for c in clips if role[c["path"]] == "train"]
    scale = mv.fit_align_scale([src[c["path"]]["X"] for c in train])
    desc = {p: mv.reference_descriptors(s["X"], s["segment_labels_dominant"]) for p, s in src.items()}
    spread = {g: mv.fit_spread([desc[c["path"]] for c in train if c["sign"] == g]) for g in {c["sign"] for c in clips}}
    out = {}
    for c in clips:
        s0 = src[c["path"]]
        for j, s in enumerate(c["samples"]):
            if not any(sp["role"] == "dominant" and sp["component"] == "movement" for sp in s["meta"]["specs"]):
                continue
            e, _ = mv.attempt_vs_reference(s["X"], s0["X"], s0["segment_labels_dominant"], spread[c["sign"]],
                                           scale, ref_desc=desc[c["path"]])
            out[(c["path"], j)] = "unmeasured" if e is None else ("clear" if e >= mv_ratio() else "ambiguous")
    return out


def mv_ratio():
    from ..dl2_data import AMBIGUITY_RATIO
    return AMBIGUITY_RATIO


def build_fold(clips, scheme, fold, movement_mode="off", spreads=None, folds_def=None, natural_clips=None,
               signer_shift=False, dtw_retime=False):
    """Items for train / val / test of one fold. Each item is a dict of numpy
    arrays plus bookkeeping (source path, session, sign, kind, tag).
    natural_clips (tcn_v2): load_clips(NATURAL_ROOT); added to TRAIN only."""
    folds_def = folds_def or load_folds(PROJECT_DIR / "configs" / f"folds_{scheme}.json")
    spreads = spreads or json.loads((BUNDLE_ROOT / f"spreads_{scheme}.json").read_text())
    role = folds_def["folds"][fold]["role"]
    signs = sign_list(clips)
    train_src = [c for c in clips if role[c["path"]] == "train"]
    # scaler: untouched REAL training clips only
    none = [next(s for s in c["samples"] if s["meta"]["tag"] == "none") for c in train_src]
    scaler = fit_scaler([s["X"] for s in none], [s["M"] for s in none], group_slices())
    scaler["sources"] = [c["path"] for c in train_src]
    out = {"train": [], "val": [], "test": []}
    mv_status = movement_v3_status(clips, role) if movement_mode == "v3" else {}
    for c in clips:
        split = role[c["path"]]
        sp = spreads[c["sign"]][str(fold)]
        for j, s in enumerate(c["samples"]):
            tg = targets_for(s, sp, movement_mode, mv_status.get((c["path"], j)))
            out[split].append({
                "X": normalise(s["X"], scaler), "M": s["M"].astype(bool), "frame_y": tg["frame_y"],
                "y": tg["y"], "w": tg["w"], "severity": tg["severity"], "severity_w": tg["severity_w"],
                "error_type": tg["error_type"], "status": tg["status"],
                "sign": signs.index(c["sign"]), "source": c["path"], "session": c["session"],
                "kind": s["meta"]["kind"], "tag": s["meta"]["tag"],
                "real": s["meta"]["tag"] == "none"})
    sigma = signer_shift_scale(out["train"]) if signer_shift else None    # training clips only
    natural_counts = None
    if natural_clips:
        nat, natural_counts = natural_items(natural_clips, role, spreads, fold, signs, scaler, movement_mode)
        out["train"] += nat
    fd = {"scheme": scheme, "fold": fold, "signs": signs, "scaler": scaler, "movement_mode": movement_mode,
          "natural_counts": natural_counts, "signer_sigma": sigma,
          "sessions": {k: folds_def["folds"][fold][f"{k}_sessions"] for k in ("train", "val", "test")},
          **out}
    if dtw_retime:                                   # tcn_v4: hybrid DTW + TCN (isl/model/retime.py)
        from .retime import retime_fold
        retime_fold(fd)
    return fd


# ----------------------------------------------------------------------------
# sign-match presentation, sampling, augmentation (training loader only)
# ----------------------------------------------------------------------------

def sign_match_weight(item):
    """Multi-error samples are excluded from the sign-match loss (undefined)."""
    return 0.0 if item["kind"] == "multi" else 1.0


def present(item, target_sign, n_signs):
    """Present an item as an attempt at `target_sign`. If it is another sign,
    only the sign-match target is defined: component losses get weight 0."""
    match = target_sign == item["sign"]
    if not match and "_orig" in item:                # tcn_v4: re-time to the TARGET sign's template
        from .retime import for_target
        item = for_target(item, target_sign)
    p = dict(item)
    p["target_sign"] = int(target_sign)
    p["match"] = np.float32(match)
    p["match_w"] = np.float32(sign_match_weight(item))
    if not match:
        p["w"] = np.zeros_like(item["w"])
        p["severity_w"] = np.zeros_like(item["severity_w"])
        p["error_type"] = np.full_like(item["error_type"], -1)
        p["frame_y"] = np.zeros_like(item["frame_y"])
    return p


def mismatch_target(item, n_signs, rng):
    others = [s for s in range(n_signs) if s != item["sign"]]
    return int(rng.choice(others))


def sampling_weights(items, correct_share=0.25):
    """Per-item weights so that correct samples (kind 'positive') make up
    `correct_share` of the draws; others share the rest uniformly."""
    pos = np.array([it["kind"] in ("positive", "natural") for it in items])   # correct samples
    w = np.where(pos, correct_share / max(pos.sum(), 1), (1 - correct_share) / max((~pos).sum(), 1))
    return w / w.sum()


def zero_masked(X, M):
    """Set every feature group to 0 on frames where its mask is False."""
    X = X.copy()
    for g, sl in group_slices():
        X[~M[:, g], sl] = 0.0
    return X


def signer_shift_scale(train_items):
    """tcn_v3: how much a whole SIGNER shifts each (normalised) feature.
    From REAL training clips only: per sign and training session, the mean of
    the clip-level feature means; the deviation of each session mean from the
    sign mean, pooled as an RMS over (sign, session). Movement (velocity)
    columns get 0 (not shifted). Returns (93,) float32."""
    per = {}
    for it in train_items:
        if not it["real"]:
            continue
        v = np.full(it["X"].shape[1], np.nan)
        for g, sl in group_slices():
            rows = it["M"][:, g]
            if rows.sum() >= 3:
                v[sl] = it["X"][rows][:, sl].mean(0)
        per.setdefault((it["sign"], it["session"]), []).append(v)
    import warnings
    devs = []
    for sign in {k[0] for k in per}:
        with warnings.catch_warnings():                 # all-NaN groups (e.g. idle non-dominant hand)
            warnings.simplefilter("ignore", RuntimeWarning)
            sess_means = [np.nanmean(np.stack(v), 0) for (sg, _), v in per.items() if sg == sign]
        if len(sess_means) < 2:
            continue
        S = np.stack(sess_means)
        devs.append(S - np.nanmean(S, 0))
    D = np.concatenate(devs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sigma = np.sqrt(np.nanmean(D ** 2, 0))
    sigma = np.nan_to_num(sigma, nan=0.0)
    sigma[MOVEMENT_COLS] = 0.0
    return sigma.astype(np.float32)


def augment(item, rng, scaler, speed_range=(0.85, 1.2), drop_frac=0.05, noise=0.05, signer_shift=None):
    """Label-preserving augmentation, all below the 2x natural-variation rule:
    re-timing (velocities rescaled in physical units so they stay consistent),
    random frame dropout (marked missing), small noise in normalised units.
    signer_shift (tcn_v3) = (sigma (93,), kappa, prob): with probability prob,
    one offset ~ N(0, (kappa*sigma)^2) is added to EVERY frame of the clip
    (a person-level shift, see signer_shift_scale). Masked groups stay exactly 0."""
    T = len(item["X"])
    n = max(4, int(round(T * rng.uniform(*speed_range))))
    idx = np.round(np.linspace(0, T - 1, n)).astype(int)
    X, M = item["X"][idx].copy(), item["M"][idx].copy()
    k = (T - 1) / max(n - 1, 1)                    # more frames -> slower -> smaller velocities
    mean, std = scaler["mean"][MOVEMENT_COLS], scaler["std"][MOVEMENT_COLS]
    X[:, MOVEMENT_COLS] = ((X[:, MOVEMENT_COLS] * std + mean) * k - mean) / std
    X += rng.normal(0, noise, X.shape).astype(np.float32)
    if signer_shift is not None:
        sigma, kappa, prob = signer_shift
        if rng.random() < prob:
            X += (rng.normal(0, 1, X.shape[1]) * kappa * sigma).astype(np.float32)[None, :]
    drop = rng.random(n) < drop_frac
    M[drop] = False
    out = dict(item)
    out.update(X=zero_masked(X, M).astype(np.float32), M=M, frame_y=item["frame_y"][idx])
    return out


def collate(items):
    """Pad a list of presented items into a batch of torch tensors."""
    import torch
    B, T = len(items), max(len(it["X"]) for it in items)
    X = np.zeros((B, T, N_FEATURES), np.float32)
    M = np.zeros((B, T, items[0]["M"].shape[1]), bool)
    pad = np.zeros((B, T), bool)              # True = real frame
    FY = np.zeros((B, T, len(TARGETS)), np.float32)
    for i, it in enumerate(items):
        n = len(it["X"])
        X[i, :n], M[i, :n], FY[i, :n], pad[i, :n] = it["X"], it["M"], it["frame_y"], True
    stack = lambda k, dt: torch.as_tensor(np.stack([it[k] for it in items]), dtype=dt)  # noqa: E731
    return {"X": torch.as_tensor(X), "M": torch.as_tensor(M), "pad": torch.as_tensor(pad),
            "frame_y": torch.as_tensor(FY), "y": stack("y", torch.float32), "w": stack("w", torch.float32),
            "severity": stack("severity", torch.long), "severity_w": stack("severity_w", torch.float32),
            "error_type": stack("error_type", torch.long),
            "target_sign": torch.as_tensor([it["target_sign"] for it in items]),
            "match": torch.as_tensor([it["match"] for it in items], dtype=torch.float32),
            "match_w": torch.as_tensor([it["match_w"] for it in items], dtype=torch.float32)}
