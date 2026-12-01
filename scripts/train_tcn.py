#!/usr/bin/env python3
"""
Train the feedback TCN for given folds and seeds (CPU; run on a compute node).

    python scripts/train_tcn.py --config configs/tcn_v1.json --scheme loso6 --folds 0 --seeds 0
    python scripts/train_tcn.py --config configs/tcn_v1.json --scheme loso6 --folds all --seeds 0 1 2

Refuses to overwrite an existing run unless --overwrite. Test items are never
used here (evaluation: scripts/evaluate_tcn.py).
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from isl.model import data  # noqa: E402
from isl.model.train import run_dir, train_run  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "tcn_v1.json"))
    ap.add_argument("--scheme", default="loso6")
    ap.add_argument("--folds", nargs="+", default=["0"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--max-epochs", type=int)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    config = json.loads(Path(args.config).read_text())
    clips = data.load_clips()
    natural = data.load_clips(data.NATURAL_ROOT) if config.get("natural") else None
    n_folds = len(json.loads((ROOT / "configs" / f"folds_{args.scheme}.json").read_text())["folds"])
    folds = range(n_folds) if args.folds == ["all"] else [int(f) for f in args.folds]
    for k in folds:
        fd = data.build_fold(clips, args.scheme, k, config["movement_mode"], natural_clips=natural,
                             signer_shift=bool(config["augment"].get("signer_shift")),
                             dtw_retime=bool(config.get("dtw_retime")))
        if fd.get("retime_counts"):
            print(f"   DTW re-timing (fold {k}): {fd['retime_counts']}", flush=True)
        if fd["natural_counts"]:
            print(f"   natural variation samples (fold {k}): {fd['natural_counts']}", flush=True)
        for seed in args.seeds:
            out = run_dir(config, args.scheme, k, seed)
            if (out / "model.pt").exists() and not args.overwrite:
                print(f"skip existing {out}")
                continue
            print(f"== {config['name']} {args.scheme} fold {k} (test {fd['sessions']['test']}, "
                  f"val {fd['sessions']['val']}) seed {seed}: train {len(fd['train'])} val {len(fd['val'])}",
                  flush=True)
            _, rec = train_run(config, fd, seed, out, log=lambda s: print(s, flush=True),
                               max_epochs=args.max_epochs)
            print(f"   best epoch {rec['best_epoch']} {rec['select_on']} score {rec['best_val_score']:.4f} -> {out}", flush=True)


if __name__ == "__main__":
    main()
