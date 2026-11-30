#!/usr/bin/env python3
"""
Baseline B: OpenHands SL-GCN (AI4Bharat), released INCLUDE checkpoint, used unchanged.

What is reused exactly (no re-implementation of the model):
  * model code: OpenHands' own DecoupledGCN encoder + FC decoder, imported from the cloned
    source (downloads/openhands/src) and built from the checkpoint's config.yaml;
  * weights: include_slgcn.zip (epoch=112-step=12203.ckpt), loaded strictly;
  * input: OpenHands' released INCLUDE pose files (MediaPipe Holistic, 75 points, Zenodo 6674324),
    with the config's test transforms: PoseSelect(mediapipe_holistic_minimal_27) and
    CenterAndScaleNormalize(shoulders, clip level), x/y only (pose_use_z_axis=False);
  * classes: sorted 'Word' values of the split file (OpenHands' INCLUDEDataset.read_glosses).

Evaluated on:
  1. the full official INCLUDE test split (817 clips) -> reproduces the checkpoint's recorded
     accuracy (sanity check of this loading code);
  2. our 9 Greetings signs: official TEST-split clips only (the others were in OpenHands'
     training set), 263-way top-1/top-5 and 9-way (argmax restricted to the 9 Greetings classes).

Caveat (from the config): OpenHands selected this checkpoint on 'val_acc' computed on the
test split, so its test accuracy is optimistic.

Run with the separate venv (no PyTorch Lightning needed):
  downloads/openhands/venv/bin/python scripts/baseline_b_openhands.py
"""

import argparse
import re
import importlib.util
import json
import pickle
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
OH = ROOT / "downloads" / "openhands"
MINIMAL_27 = [0, 2, 5, 11, 12, 13, 14, 33, 37, 38, 41, 42, 45, 46, 49, 50, 53, 54, 58, 59, 62, 63, 66, 67, 70, 71, 74]
SHOULDERS = [3, 4]                     # indexes inside the 27 (pose 11, 12)


def _load_module(name, path, package):
    spec = importlib.util.spec_from_file_location(f"{package}.{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def openhands_model(src, cfg):
    """Build Network(encoder, decoder) from OpenHands' own module files (package __init__s,
    which import optional heavy dependencies, are bypassed)."""
    pkg = "oh_graph"
    sys.modules[pkg] = types.ModuleType(pkg)
    sys.modules[pkg].__path__ = [str(src / "openhands/models/encoder/graph")]
    _load_module("graph_utils", src / "openhands/models/encoder/graph/graph_utils.py", pkg)
    gcn = _load_module("decoupled_gcn", src / "openhands/models/encoder/graph/decoupled_gcn.py", pkg)
    fc = _load_module("fc", src / "openhands/models/decoder/fc.py", "oh_dec")
    enc = gcn.DecoupledGCN(in_channels=2, **cfg.model.encoder.params)
    dec = fc.FC(n_features=enc.n_out_features, num_class=263, **cfg.model.decoder.params)
    net = torch.nn.Module()
    net.encoder, net.decoder = enc, dec
    return net


def load_checkpoint(path):
    class Dummy:
        def __init__(self, *a, **k):
            pass

        def __setstate__(self, s):
            self.__dict__["_state"] = s

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if mod.startswith("pytorch_lightning"):
                return Dummy
            return super().find_class(mod, name)

    pm = types.ModuleType("pm")
    pm.Unpickler, pm.load = U, pickle.load
    ck = torch.load(path, map_location="cpu", weights_only=False, pickle_module=pm)
    sd = {k[len("model."):]: v for k, v in ck["state_dict"].items() if k.startswith("model.")}
    return sd, ck


def transform(kps):
    """kps (T, 75, >=2) -> tensor (2, T, 27): PoseSelect + clip-level CenterAndScaleNormalize."""
    x = torch.tensor(np.asarray(kps, np.float32)[:, :, :2])[:, MINIMAL_27, :]     # T V C
    p1, p2 = x[:, SHOULDERS[0]], x[:, SHOULDERS[1]]
    center = torch.mean((p1 + p2) / 2, dim=0)
    mean_dist = torch.mean(torch.sqrt(((p1 - p2) ** 2).sum(-1)))
    scale = 1.0 / mean_dist
    if not torch.isinf(scale).any():
        x = (x - center) * scale
    return x.permute(2, 0, 1)


def find_pose(pose_root, file_path):
    p = pose_root / (str(Path(file_path).with_suffix("")) + ".pkl")
    return p if p.exists() else None


def to_model_coords(kps, vid_shape):
    """The released pose files store pixel coordinates (vid_shape = (1080, 1920)). The checkpoint
    reproduces its recorded accuracy only when x is divided by vid_shape[0] and y by vid_shape[1]
    (checked on a random 250-clip sample of the test split: pixel 0.464, x/W,y/H 0.068,
    x/vid_shape[0],y/vid_shape[1] 0.896). This is a reproduction choice, not tuning: it is the only
    convention consistent with the published model, and it is reported with the results."""
    k = np.asarray(kps, np.float64)
    return k / np.array([vid_shape[0], vid_shape[1], 1.0])


@torch.no_grad()
def logits_for(net, pose_path):
    d = pickle.load(open(pose_path, "rb"))
    x = transform(to_model_coords(d["keypoints"], d["vid_shape"]))[None]
    return net.decoder(net.encoder(x))[0].numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose-root", default=str(OH / "INCLUDE_pose"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "baseline_b"))
    args = ap.parse_args()
    torch.set_num_threads(4)
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(OH / "include_slgcn/include/sl_gcn/config.yaml")
    net = openhands_model(OH / "src", cfg)
    sd, ck = load_checkpoint(next((OH / "include_slgcn/include/sl_gcn").glob("*.ckpt")))
    net.load_state_dict(sd, strict=True)
    net.eval()
    split = OH / "include_metadata/Train_Test_Split"
    train = pd.read_csv(split / "train_include.csv")
    test = pd.read_csv(split / "test_include.csv")
    # the model's class order = sorted 'Word' of the TRAINING split file (INCLUDEDataset.read_glosses);
    # the test file writes "49. How are you" where the train file writes "49.Howareyou": labels are
    # matched by a canonical name (no whitespace, lower case); the sorted order is checked to be identical
    canon = lambda w: re.sub(r"\s+", "", str(w)).lower()                       # noqa: E731
    glosses = sorted(set(train["Word"]))
    assert len(glosses) == 263, len(glosses)
    assert [canon(g) for g in glosses] == [canon(g) for g in sorted(set(test["Word"]))], "class order differs"
    gid = {canon(g): i for i, g in enumerate(glosses)}
    test = test.assign(Word=test["Word"].map(canon))
    glosses = [canon(g) for g in glosses]
    pose_root = Path(args.pose_root)
    # pose files may sit under a top folder inside the archive
    if not any(pose_root.glob("Greetings")):
        cands = [p for p in pose_root.iterdir() if p.is_dir() and (p / "Greetings").exists()]
        if cands:
            pose_root = cands[0]

    # 1. full official test split (sanity check)
    full = []
    missing = 0
    for _, r in test.iterrows():
        p = find_pose(pose_root, r["FilePath"])
        if p is None:
            missing += 1
            continue
        lg = logits_for(net, p)
        full.append((gid[r["Word"]], int(np.argmax(lg)), np.argsort(-lg)[:5].tolist()))
    acc = float(np.mean([t == p for t, p, _ in full]))
    top5 = float(np.mean([t in k for t, _, k in full]))

    # 2. Greetings, official test-split clips only
    greet = [g for g in glosses if g in set(test.loc[test["Category"] == "Greetings", "Word"])]
    assert len(greet) == 9, greet
    gidx = [gid[g] for g in greet]
    rows = []
    for _, r in test[test["Category"] == "Greetings"].iterrows():
        p = find_pose(pose_root, r["FilePath"])
        if p is None:
            rows.append({"file": r["FilePath"], "word": r["Word"], "pose_found": False})
            continue
        lg = logits_for(net, p)
        e9 = np.exp(lg[gidx] - lg[gidx].max())
        rows.append({"file": r["FilePath"], "word": r["Word"], "pose_found": True,
                     "pred_263": glosses[int(np.argmax(lg))],
                     "top5_263": [glosses[i] for i in np.argsort(-lg)[:5]],
                     "pred_9": greet[int(np.argmax(lg[gidx]))],
                     "probs_9": dict(zip(greet, np.round(e9 / e9.sum(), 4).tolist()))})
    ok = [x for x in rows if x["pose_found"]]
    out = {
        "model": "OpenHands SL-GCN (decoupled-gcn + fc), include_slgcn.zip, unchanged",
        "checkpoint_epoch": ck.get("epoch"),
        "checkpoint_recorded_best_val_acc_on_test_split": float(
            next(iter(v for v in ck["callbacks"].values() if "best_score" in v))["best_score"]),
        "full_test_split": {"n": len(full), "missing_pose": missing, "top1": round(acc, 4), "top5": round(top5, 4)},
        "greetings_test_split": {
            "n": len(ok), "missing_pose": len(rows) - len(ok),
            "top1_263": round(float(np.mean([x["pred_263"] == x["word"] for x in ok])), 4),
            "top5_263": round(float(np.mean([x["word"] in x["top5_263"] for x in ok])), 4),
            "top1_9way": round(float(np.mean([x["pred_9"] == x["word"] for x in ok])), 4)},
        "classes_9": greet,
        "items": rows,
        "coordinates": "pose pixels divided by (vid_shape[0], vid_shape[1]) for x, y (see to_model_coords)",
        "caveat": "Checkpoint was selected on val_acc computed on the official test split (config valid_pipeline).",
    }
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "openhands_slgcn.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("items",)}, indent=1))


if __name__ == "__main__":
    main()
