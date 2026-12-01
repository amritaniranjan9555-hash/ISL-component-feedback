"""
TCN inference for ONE attempt (Phase 0 of the prototype).

Uses exactly the code the model was trained and evaluated with:
    landmarks (isl.extraction / dataset .npz)
      -> isl.pipeline.process              (cleaning, v1 features, segmentation)
      -> isl.features_v2.compute_features_v2 (93 features + 9 masks, roles: dominant = right)
      -> isl.model.data.normalise          (the bundle's TRAINING-session scaler)
      -> 3 FeedbackTCN seed models, logits averaged (Ensemble)
      -> calibration from the bundle (Platt fitted on the fold's VALIDATION session),
         decisions with isl.model.evaluate thresholds on the calibrated score scale.

The model bundle is produced by scripts/export_tcn_bundle.py (manifest.json with
checkpoint paths + sha256, scaler, signs, calibration, provenance).

This module reports MODEL OUTPUTS only. What may be shown to a learner is
decided by isl/feedback_policy.py (location and movement are never shown).
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ..descriptors import hand_descriptors
from ..features_v2 import COMPONENTS, ROLES, compute_features_v2, role_hands
from ..landmarks_io import PROJECT_DIR
from ..pipeline import process, to_arrays
from ..reference_bank import DEFAULT_CRITERIA, hand_quality
from .data import normalise
from .evaluate import _score, decision, sigmoid
from .tcn import FeedbackTCN

TARGETS = [f"{r}.{c}" for r in ROLES for c in COMPONENTS]          # same order as the model outputs


class Ensemble(torch.nn.Module):
    """Average of several models' raw outputs (logits)."""
    def __init__(self, models):
        super().__init__()
        self.models = torch.nn.ModuleList(models)

    def forward(self, X, M, pad, target_sign):
        outs = [m(X, M, pad, target_sign) for m in self.models]
        avg = {k: torch.stack([o[k] for o in outs]).mean(0) for k in ("clip", "match", "severity", "frame", "attention")}
        avg["error_type"] = {k: torch.stack([o["error_type"][k] for o in outs]).mean(0) for k in outs[0]["error_type"]}
        return avg


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


class BundleError(RuntimeError):
    """The model bundle is missing, incomplete or does not match its checkpoints."""


class Bundle:
    """A deployable model: seed models + scaler + calibration + metadata."""

    def __init__(self, manifest_path, verify=True, threads=4):
        manifest_path = Path(manifest_path)
        if not manifest_path.exists():
            raise BundleError(f"model bundle not found: {manifest_path}")
        self.manifest = json.loads(manifest_path.read_text())
        self.root = PROJECT_DIR                         # checkpoint paths are project-relative
        m = self.manifest
        self.signs = m["signs"]
        self.two_handed = set(m["two_handed_signs"])
        self.dominant = m["dominant_hand"]
        self.scaler = {"mean": np.asarray(m["scaler"]["mean"], np.float32),
                       "std": np.asarray(m["scaler"]["std"], np.float32)}
        self.calibration = m["calibration"]
        self.templates = None                           # tcn_v4: DTW re-timing templates per sign index
        if m.get("templates"):
            tp = self.root / m["templates"]["path"]
            if not tp.exists():
                raise BundleError(f"templates missing: {tp}")
            if verify and sha256(tp) != m["templates"]["sha256"]:
                raise BundleError(f"templates hash mismatch: {tp}")
            z = np.load(tp)
            self.templates = {int(k[2:]): {"X": z[k], "M": z["M_" + k[2:]]} for k in z.files if k.startswith("X_")}
            for k, v in (m["templates"].get("active_frames") or {}).items():
                self.templates[int(k)]["active"] = None if v is None else tuple(v)
        torch.set_num_threads(threads)
        models = []
        for member in m["members"]:
            path = self.root / member["checkpoint"]
            if not path.exists():
                raise BundleError(f"checkpoint missing: {path}")
            if verify and sha256(path) != member["sha256"]:
                raise BundleError(f"checkpoint hash mismatch: {path}")
            mc = m["model_config"]
            net = FeedbackTCN(n_signs=len(self.signs), C=mc["C"], sign_dim=mc["sign_dim"],
                              dilations=tuple(mc["dilations"]), dropout=mc["dropout"])
            net.load_state_dict(torch.load(path, map_location="cpu"))
            models.append(net.eval())
        self.model = Ensemble(models).eval()

    def sign_index(self, sign):
        if sign not in self.signs:
            raise ValueError(f"unsupported sign {sign!r}")
        return self.signs.index(sign)


# ----------------------------------------------------------------------------
# features (unchanged training-time code)
# ----------------------------------------------------------------------------

def features_from_landmarks(raw, dominant="right"):
    """raw landmark dict -> X (T, 93) with NaN, M (T, 9), plus the cleaned
    sequence, v1 arrays (for quality checks) and segmentation."""
    clean, feats, segs = process(raw)
    F2 = compute_features_v2(raw, clean, feats, dominant)
    arrays = to_arrays(raw, clean, feats, segs)
    return {"X": F2["X"], "M": F2["M"], "clean": clean, "arrays": arrays, "segs": segs,
            "roles": F2["roles"], "fps": float(clean["fps"]), "T": int(clean["T"])}


def hand_quality_by_role(arrays, roles):
    return {role: hand_quality(arrays, hand, DEFAULT_CRITERIA) for role, hand in roles.items()}


# ----------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------

def _to_attempt_frames(frame_tpl, groups, T_att):
    """(targets, T_tpl) template-timeline frame logits -> (targets, T_att):
    each attempt frame takes the max over the template frames it was mapped to;
    attempt frames used by no template frame take the nearest used frame."""
    out = np.full((frame_tpl.shape[0], T_att), -np.inf, np.float32)
    for j, rows in enumerate(groups):
        for t in rows:
            out[:, t] = np.maximum(out[:, t], frame_tpl[:, j])
    used = np.flatnonzero(np.isfinite(out[0]))
    for t in range(T_att):
        if not np.isfinite(out[0, t]):
            out[:, t] = out[:, used[np.argmin(np.abs(used - t))]]
    return out


def _attempt_to_template(groups, T_att):
    """For every attempt frame: the (mean) template frame it was aligned to;
    attempt frames not used by any template frame take the nearest used one."""
    acc = [[] for _ in range(T_att)]
    for j, rows in enumerate(groups):
        for t in rows:
            acc[t].append(j)
    used = [t for t in range(T_att) if acc[t]]
    out = []
    for t in range(T_att):
        src = t if acc[t] else min(used, key=lambda u: abs(u - t))
        out.append(float(np.mean(acc[src])))
    return out


@torch.no_grad()
def model_outputs(bundle, X, M, sign):
    """Raw averaged outputs for one attempt presented as `sign`. With a tcn_v4
    bundle the attempt is first re-timed by DTW onto `sign`'s template (exactly
    as in training, isl/model/retime.py); frame outputs are mapped back to the
    attempt's own frames."""
    Xn = normalise(X, bundle.scaler)
    M = np.asarray(M, bool)
    T_att, groups, retime_mode = len(Xn), None, None
    if bundle.templates is not None:
        from .retime import align_path, frame_map, linear_map, resample
        tpl = bundle.templates[bundle.sign_index(sign)]
        path = align_path(Xn, M, tpl["X"], tpl["M"])
        groups = frame_map(path, T_att, len(tpl["X"])) if path is not None else linear_map(T_att, len(tpl["X"]))
        retime_mode = "dtw" if path is not None else "linear"
        Xn, M, _ = resample(Xn, M, groups)
    T = len(Xn)
    out = bundle.model(torch.as_tensor(Xn[None]), torch.as_tensor(M[None]),
                       torch.ones(1, T, dtype=torch.bool), torch.tensor([bundle.sign_index(sign)]))
    frame = out["frame"][0].numpy()
    to_template = None
    if groups is not None:
        frame = _to_attempt_frames(frame, groups, T_att)
        to_template = _attempt_to_template(groups, T_att)
    return {"clip": out["clip"][0].numpy(), "frame": frame, "match": float(out["match"][0]),
            "severity": out["severity"][0].numpy(), "retime": retime_mode, "to_template": to_template,
            "error_type": {k: v[0].numpy() for k, v in out["error_type"].items()}}


def calibrated_targets(bundle, raw_out, active_range=None):
    """Per target: logit, calibrated score/probability, decision (error /
    uncertain / ok) and the peak frame of the frame head (inside the active
    range when known). Targets without calibration get decision None."""
    res = {}
    for i, t in enumerate(TARGETS):
        c = bundle.calibration["targets"].get(t)
        entry = {"logit": float(raw_out["clip"][i]), "calibrated": bool(c and c.get("calibrated"))}
        if entry["calibrated"]:
            s = float(_score(raw_out["clip"][i], c))
            entry.update(score=s, probability=float(sigmoid(s)), decision=decision(s, c))
        else:
            entry.update(score=None, probability=None, decision=None)
        fr = raw_out["frame"][i]
        lo, hi = (active_range if active_range else (0, len(fr) - 1))
        entry["peak_frame"] = int(lo + np.argmax(fr[lo:hi + 1]))
        res[t] = entry
    return res


def sign_check(bundle, raw_out):
    c = bundle.calibration["match"]
    s = float(_score(raw_out["match"], c))
    return {"score": s, "probability": float(sigmoid(s)), "below_threshold": s < c["tau_score"]}


from ..hand_height import hand_peaks  # noqa: E402


@torch.no_grad()
def recognise(bundle, X, M):
    """9-way recognition with the existing model, no retraining (same readout as
    scripts/baseline_b_compare_tcn.py, docs/BASELINE_B_OPENHANDS.md): the attempt
    is presented as every supported sign (re-timed onto that sign's template for
    a DTW bundle) and the raw sign-match logit of the ensemble is taken per sign;
    the ranking is by that logit."""
    scores = [(s, float(model_outputs(bundle, X, M, s)["match"])) for s in bundle.signs]
    scores.sort(key=lambda p: -p[1])
    return {"top": scores[0][0], "ranking": [{"sign": s, "logit": round(v, 3)} for s, v in scores]}


def analyze_landmarks(bundle, raw, sign):
    """Full model analysis of one landmark recording (no display policy)."""
    if sign not in bundle.signs:
        raise ValueError(f"unsupported sign {sign!r}")
    f = features_from_landmarks(raw, bundle.dominant)
    roles = role_hands(bundle.dominant)
    quality = hand_quality_by_role(f["arrays"], roles)
    pose_cov = float(np.mean(f["arrays"]["pose_valid"])) if f["T"] else 0.0
    dom_ar = quality["dominant"]["active_range"]
    out = model_outputs(bundle, f["X"], f["M"], sign)
    tempo = {"ratio": None, "status": "unknown", "attempt_frames": None}
    if bundle.templates is not None:                     # DTW tempo check (isl/tempo.py)
        from ..tempo import tempo_ratio, tempo_status
        tpl = bundle.templates[bundle.sign_index(sign)]
        r, span = tempo_ratio(normalise(f["X"], bundle.scaler), f["M"], tpl, tpl.get("active"))
        act = tpl.get("active")
        tempo = {"ratio": r, "status": tempo_status(r), "attempt_frames": span,
                 "reference_frames": None if act is None else int(act[1] - act[0] + 1)}
    return {
        "tempo": tempo,
        "sign": sign, "fps": f["fps"], "n_frames": f["T"],
        "pose_coverage": pose_cov,
        "hand_quality": quality,
        "signing_detected": dom_ar is not None,
        "active_range_frames": dom_ar,
        "segments_dominant": quality["dominant"]["segments"],
        "targets": calibrated_targets(bundle, out, tuple(dom_ar) if dom_ar else None),
        "sign_check": sign_check(bundle, out),
        "recognition": recognise(bundle, f["X"], f["M"]) if f["T"] else None,
        "hand_peaks": hand_peaks(raw, with_frames=True),        # rule-based hand-height check (isl/hand_height.py)
        "two_handed_sign": sign in bundle.two_handed,
        "roles": roles,
        # measured descriptors (no model) for the validated handshape hints (isl/hints.py)
        "hand_descriptors": {r: hand_descriptors(f["arrays"], h) for r, h in roles.items()},
        "alignment_to_template": out.get("to_template"),     # attempt frame -> reference frame (DTW)
        "reference_fps": 15.0,
        "X": f["X"], "M": f["M"], "raw_outputs": out,
    }
