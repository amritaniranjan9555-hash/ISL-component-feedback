"""
Training loop for the feedback TCN (M5 step 5.3).

One run = (config, scheme, fold, seed). Uses ONLY the fold's training items
for gradient steps and its validation items for early stopping; the test
items are not touched here. Writes to checkpoints/<config>/<scheme>/fold<k>/seed<s>/:
    model.pt        best state dict (lowest validation loss)
    run.json        config, seed, fold sessions, signs, scaler, git commit,
                    data manifest hash, per-epoch log, best epoch
"""

import hashlib
import json
import subprocess
import time

import numpy as np
import torch

from ..landmarks_io import PROJECT_DIR
from . import data
from .losses import feedback_loss
from .tcn import FeedbackTCN, n_parameters

CKPT_ROOT = PROJECT_DIR / "checkpoints"


def run_dir(config, scheme, fold, seed):
    return CKPT_ROOT / config["name"] / scheme / f"fold{fold}" / f"seed{seed}"


def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_DIR, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return None


def _manifest_hash():
    p = data.BUNDLE_ROOT / "manifest.json"
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() else None


def validation_presentations(items, n_signs, seed=12345):
    """Fixed evaluation set: every item as its own sign, plus every non-multi
    item once as a (seeded) other sign."""
    rng = np.random.default_rng(seed)
    out = [data.present(it, it["sign"], n_signs) for it in items]
    out += [data.present(it, data.mismatch_target(it, n_signs, rng), n_signs)
            for it in items if it["kind"] != "multi"]
    return out


def build_model(config, n_signs):
    m = config["model"]
    return FeedbackTCN(n_signs=n_signs, C=m["C"], sign_dim=m["sign_dim"], dilations=tuple(m["dilations"]),
                       dropout=m["dropout"])


@torch.no_grad()
def predict(model, presented, batch_size=256):
    """Run the model over presented items -> numpy dict (clip, match, severity,
    frame (list), error_type (dict of arrays)), in input order."""
    model.eval()
    res = {"clip": [], "match": [], "severity": [], "frame": [], "error_type": {}}
    for i in range(0, len(presented), batch_size):
        chunk = presented[i:i + batch_size]
        b = data.collate(chunk)
        out = model(b["X"], b["M"], b["pad"], b["target_sign"])
        res["clip"].append(out["clip"].numpy())
        res["match"].append(out["match"].numpy())
        res["severity"].append(out["severity"].numpy())
        for j, it in enumerate(chunk):
            res["frame"].append(out["frame"][j, :, :len(it["X"])].numpy())
        for k, v in out["error_type"].items():
            res["error_type"].setdefault(k, []).append(v.numpy())
    for k in ("clip", "match", "severity"):
        res[k] = np.concatenate(res[k]) if res[k] else np.zeros((0,))
    res["error_type"] = {k: np.concatenate(v) for k, v in res["error_type"].items()}
    return res


def val_auroc(pred, items, presented, targets=None):
    """Threshold-free validation score: mean AUROC over the assessed component
    targets (own-sign presentations) and the sign-match head."""
    from .evaluate import ASSESSED, auroc
    n = len(items)
    W = np.stack([it["w"] for it in items])
    Y = np.stack([it["y"] for it in items])
    per = {}
    if targets is None:                          # training selection: + dominant movement when it is labelled (v4)
        targets = sorted(set(ASSESSED) | {i for i in range(W.shape[1]) if (W[:, i] > 0).any()})
    for i in targets:
        used = W[:, i] > 0
        per[i] = auroc(pred["clip"][:n][used, i], Y[used, i])
    my = np.array([p["match"] for p in presented]).astype(bool)
    mw = np.array([p["match_w"] for p in presented]) > 0
    per["match"] = auroc(pred["match"][mw], my[mw])
    vals = [v for v in per.values() if v is not None]
    return float(np.mean(vals)), per


@torch.no_grad()
def evaluate_loss(model, presented, loss_weights, batch_size=256):
    model.eval()
    tot, n, parts = 0.0, 0, {}
    for i in range(0, len(presented), batch_size):
        b = data.collate(presented[i:i + batch_size])
        out = model(b["X"], b["M"], b["pad"], b["target_sign"])
        loss, terms = feedback_loss(out, b, loss_weights)
        k = len(presented[i:i + batch_size])
        tot += float(loss) * k
        n += k
        for t, v in terms.items():
            parts[t] = parts.get(t, 0.0) + v * k
    return tot / max(n, 1), {t: v / max(n, 1) for t, v in parts.items()}


def train_run(config, fold_data, seed, out_dir=None, log=print, max_epochs=None):
    torch.set_num_threads(config.get("threads", 4))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n_signs = len(fold_data["signs"])
    model = build_model(config, n_signs)
    o = config["optim"]
    opt = torch.optim.AdamW(model.parameters(), lr=o["lr"], weight_decay=o["weight_decay"])
    train = fold_data["train"]
    p = data.sampling_weights(train, config["sampling"]["correct_share"])
    val_pres = validation_presentations(fold_data["val"], n_signs)
    steps = int(np.ceil(len(train) / o["batch_size"]))
    best, best_state, best_epoch, bad, history = np.inf, None, -1, 0, []
    aug = config["augment"]
    ss = aug.get("signer_shift")
    shift = ((fold_data["signer_sigma"], ss["kappa"], ss["prob"])
             if ss and fold_data.get("signer_sigma") is not None else None)
    if ss and shift is None:
        raise ValueError("config asks for signer_shift but the fold data have no signer_sigma")
    for epoch in range(max_epochs or o["max_epochs"]):
        model.train()
        t0, tr_loss = time.time(), 0.0
        for _ in range(steps):
            idx = rng.choice(len(train), o["batch_size"], p=p)
            batch_items = []
            for i in idx:
                it = data.augment(train[i], rng, fold_data["scaler"], tuple(aug["speed_range"]),
                                  aug["drop_frac"], aug["noise"], shift)
                tgt = (data.mismatch_target(it, n_signs, rng) if rng.random() < config["sampling"]["mismatch_share"]
                       else it["sign"])
                batch_items.append(data.present(it, tgt, n_signs))
            b = data.collate(batch_items)
            out = model(b["X"], b["M"], b["pad"], b["target_sign"])
            loss, _ = feedback_loss(out, b, config["loss_weights"])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), o["grad_clip"])
            opt.step()
            tr_loss += float(loss.detach())
        vl, vparts = evaluate_loss(model, val_pres, config["loss_weights"])
        va, va_per = val_auroc(predict(model, val_pres), fold_data["val"], val_pres)
        history.append({"epoch": epoch, "train_loss": tr_loss / steps, "val_loss": vl, "val_terms": vparts,
                        "val_auroc_mean": va, "seconds": round(time.time() - t0, 1)})
        log(f"epoch {epoch:3d}  train {tr_loss / steps:.4f}  val {vl:.4f}  auroc {va:.4f}  "
            + " ".join(f"{k}={v:.3f}" for k, v in vparts.items()) + f"  ({time.time() - t0:.0f}s)")
        score = -va if config.get("select_on", "val_loss") == "val_auroc" else vl
        if score < best - 1e-4:
            best, best_epoch, bad = score, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= o["patience"]:
                break
    model.load_state_dict(best_state)
    record = {"config": config, "seed": seed, "scheme": fold_data["scheme"], "fold": fold_data["fold"],
              "sessions": fold_data["sessions"], "signs": fold_data["signs"],
              "movement_mode": fold_data["movement_mode"], "n_parameters": n_parameters(model),
              "natural_counts": fold_data.get("natural_counts"),
              "retime_counts": fold_data.get("retime_counts"),
              "templates": ({str(s): t["source"] for s, t in fold_data["templates"].items()}
                            if fold_data.get("templates") else None),
              "signer_sigma": (None if fold_data.get("signer_sigma") is None
                               else fold_data["signer_sigma"].tolist()),
              "n_items": {k: len(fold_data[k]) for k in ("train", "val", "test")},
              "scaler": {"mean": fold_data["scaler"]["mean"].tolist(), "std": fold_data["scaler"]["std"].tolist(),
                         "sources": fold_data["scaler"]["sources"]},
              "git_commit": _git_commit(), "data_manifest_sha256_16": _manifest_hash(),
              "best_epoch": best_epoch, "best_val_score": best, "select_on": config.get("select_on", "val_loss"), "history": history}
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), out_dir / "model.pt")
        if fold_data.get("templates"):                   # needed to re-time attempts at inference
            np.savez_compressed(out_dir / "templates.npz",
                                **{f"X_{s}": t["X"] for s, t in fold_data["templates"].items()},
                                **{f"M_{s}": t["M"] for s, t in fold_data["templates"].items()})
        (out_dir / "run.json").write_text(json.dumps(record, indent=1))
    return model, record


def load_run(path):
    """(model, run record) from a run directory."""
    rec = json.loads((path / "run.json").read_text())
    model = build_model(rec["config"], len(rec["signs"]))
    model.load_state_dict(torch.load(path / "model.pt", map_location="cpu"))
    model.eval()
    return model, rec
