#!/usr/bin/env python3
"""
Baseline B comparison: our TCN as a 9-way recogniser on the SAME clips as OpenHands SL-GCN.

Clips: our Greetings clips that are in INCLUDE's official TEST split (never seen by OpenHands)
and usable in our pipeline. Each clip is scored by the loso6 fold whose TEST session contains it,
so it was seen by neither that fold's training nor its validation.

Recognition with the existing model, no retraining: the clip (real, unperturbed) is presented as
each of the 9 signs; the sign-match head's logit (3-seed ensemble) is taken per sign; prediction =
argmax. This uses the head as a verifier for every candidate sign, so it is a fair 9-way readout.

    python scripts/baseline_b_compare_tcn.py          (compute node, isl_dl env)
"""

import json
import sys
from pathlib import Path

import csv

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from isl.model import data  # noqa: E402
from isl.model.infer import Ensemble  # noqa: E402
from isl.model.train import load_run, predict, run_dir  # noqa: E402

SPLIT = ROOT / "downloads/openhands/include_metadata/Train_Test_Split/test_include.csv"


def key(path):
    p = Path(path)
    return f"{p.parent.name}/{p.stem}"          # "48. Hello/MVI_9914"


def main():
    torch.set_num_threads(4)
    with open(SPLIT, newline="") as f:
        oh_test = {key(r["FilePath"]) for r in csv.DictReader(f) if r["Category"] == "Greetings"}
    clips = data.load_clips()
    out = {"n_openhands_test_greetings": len(oh_test), "models": {}}
    for cfg_name in ("tcn_v3", "tcn_v4"):
        config = json.loads((ROOT / "configs" / f"{cfg_name}.json").read_text())
        rows = []
        for fold in range(6):
            fd = data.build_fold(clips, "loso6", fold, config["movement_mode"],
                                 dtw_retime=bool(config.get("dtw_retime")))
            items = [it for it in fd["test"] if it["real"] and key(it["source"]) in oh_test]
            if not items:
                continue
            runs = [load_run(run_dir(config, "loso6", fold, s)) for s in (0, 1, 2)]
            model = Ensemble([m for m, _ in runs]).eval()
            n = len(fd["signs"])
            pres = [data.present(it, s, n) for it in items for s in range(n)]
            match = predict(model, pres)["match"].reshape(len(items), n)
            for it, m in zip(items, match):
                rows.append({"file": it["source"], "session": it["session"], "fold": fold,
                             "true": fd["signs"][it["sign"]], "pred": fd["signs"][int(np.argmax(m))],
                             "match_logits": dict(zip(fd["signs"], np.round(m, 3).tolist()))})
        acc = float(np.mean([r["true"] == r["pred"] for r in rows])) if rows else None
        out["models"][cfg_name] = {"n": len(rows), "top1_9way": None if acc is None else round(acc, 4),
                                   "items": rows}
        print(cfg_name, len(rows), acc, flush=True)
    covered = {key(r["file"]) for r in out["models"]["tcn_v3"]["items"]}
    out["openhands_test_clips_not_usable_in_our_pipeline"] = sorted(oh_test - covered)
    dst = ROOT / "reports" / "baseline_b"
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "tcn_recognition.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
