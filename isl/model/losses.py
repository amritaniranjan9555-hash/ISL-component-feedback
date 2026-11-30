"""
Losses for the feedback TCN (docs/TCN_DESIGN.md sections 2 and 5).

Every term is weighted by the per-sample, per-target weights from
isl.model.data (0 for ambiguous / unmeasured / movement-off / mismatch
presentations), and normalised by the sum of its weights, so excluded
labels contribute nothing (neither as errors nor as correct).

The "severity-aware margin" of the old blueprint is not used: it acted on
prototype distances, and the prototypes were dropped (approved 2026-11-20).
"""

import torch
import torch.nn.functional as F

from .tcn import STREAMS

DEFAULT_WEIGHTS = {"clip": 1.0, "frame": 0.5, "severity": 0.25, "error_type": 0.25, "match": 1.0}


def _wmean(loss, w):
    s = w.sum()
    return (loss * w).sum() / s if s > 0 else loss.sum() * 0.0


def feedback_loss(out, batch, weights=None):
    lw = dict(DEFAULT_WEIGHTS, **(weights or {}))
    w = batch["w"]                                                     # (B, 8)
    terms = {}
    terms["clip"] = _wmean(F.binary_cross_entropy_with_logits(out["clip"], batch["y"], reduction="none"), w)
    # frame targets: every real frame of a target whose clip label is used
    fw = w[:, :, None] * batch["pad"][:, None, :].to(w.dtype)          # (B, 8, T)
    fy = batch["frame_y"].transpose(1, 2)                              # (B, 8, T)
    terms["frame"] = _wmean(F.binary_cross_entropy_with_logits(out["frame"], fy, reduction="none"), fw)
    # ordinal severity: cumulative targets [sev >= 1, sev >= 2] for clear positives
    sev = batch["severity"]
    cum = torch.stack([(sev >= 1), (sev >= 2)], -1).to(w.dtype)       # (B, 8, 2)
    sw = batch["severity_w"][..., None].expand_as(cum)
    terms["severity"] = _wmean(F.binary_cross_entropy_with_logits(out["severity"], cum, reduction="none"), sw)
    et_losses, et_n = [], 0
    for i, (role, comp) in enumerate(STREAMS):
        tgt = batch["error_type"][:, i]
        keep = tgt >= 0
        if keep.any():
            et_losses.append(F.cross_entropy(out["error_type"][f"{role}.{comp}"][keep], tgt[keep], reduction="sum"))
            et_n += int(keep.sum())
    terms["error_type"] = sum(et_losses) / et_n if et_n else out["clip"].sum() * 0.0
    terms["match"] = _wmean(F.binary_cross_entropy_with_logits(out["match"], batch["match"], reduction="none"),
                            batch["match_w"])
    total = sum(lw[k] * v for k, v in terms.items())
    return total, {k: float(v.detach()) for k, v in terms.items()}
