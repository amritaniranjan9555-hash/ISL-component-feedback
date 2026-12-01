"""Validation-only diagnostic: per-descriptor scores vs OTHER-signer references."""
import sys, glob, collections
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
import numpy as np
from isl import movement_dtw as mv
from isl.folds import load_folds
from isl.landmarks_io import DATA_VARIANT, DL2_ROOT  # noqa: E402
from pathlib import Path
from isl.synthesis_v2 import load_bundle
ROOT = str(__import__("pathlib").Path(__file__).resolve().parent.parent)
folds = load_folds(f"{ROOT}/configs/folds_loso6.json")
clips = []
for p in sorted(glob.glob(f"{DL2_ROOT}/synth_v2/*/*.npz")):
    S, info = load_bundle(p)
    src = next(s for s in S if s["meta"]["tag"] == "none")
    clips.append({"path": str(info["source_path"]), "sign": str(info["sign_name"]), "S": S, "X": src["X"],
                  "labels": src["segment_labels_dominant"], "desc": mv.reference_descriptors(src["X"], src["segment_labels_dominant"])})
signs = sorted({c["sign"] for c in clips})
res = collections.defaultdict(list)
res_n = collections.Counter()
for f in folds["folds"]:
    role = f["role"]
    train = [c for c in clips if role[c["path"]] == "train"]
    scale = mv.fit_align_scale([c["X"] for c in train])
    for s in signs:
        tr = [c for c in train if c["sign"] == s]
        spread = mv.fit_spread([c["desc"] for c in tr])
        refs = [(c["X"], mv.reference_segment(c["X"], c["labels"]), c["desc"]) for c in tr if c["desc"] is not None]
        for c in [c for c in clips if role[c["path"]] == "val" and c["sign"] == s]:
            for smp in c["S"]:
                m = smp["meta"]
                if m["tag"] == "none": key = "real"
                elif m["kind"] == "single" and m["specs"][0]["component"] == "movement" and m["specs"][0]["severity"] >= 2:
                    key = m["specs"][0]["type"]
                else: continue
                parts = collections.defaultdict(list); ok_refs = 0; combined = []
                for Xr, seg, d in refs:
                    e, pp = mv.effect(d, mv.attempt_descriptors(smp["X"], Xr, seg, scale), spread)
                    if e is not None:
                        ok_refs += 1
                        combined.append(e)
                        for k, v in pp.items(): parts[k].append(v)
                res_n[key] += 1
                if ok_refs >= 3:
                    row = {k: float(np.median(v)) for k, v in parts.items()}
                    row["combined"] = float(np.median(combined))      # = MovementScorer.score
                    res[key].append(row)
def auc(n, p):
    n, p = np.array(n), np.array(p); return float(((p[:, None] > n[None]).mean() + 0.5 * (p[:, None] == n[None]).mean()))
print("variant:", DATA_VARIANT or "15fps")
print("measurable / total:", {k: f"{len(v)}/{res_n[k]}" for k, v in res.items()})
out = {"variant": DATA_VARIANT or "15fps", "measurable": {k: [len(v), res_n[k]] for k, v in res.items()}, "auroc": {}}
real_all = res["real"]
for d in ("extent", "path", "shape", "combined"):
    real = [r[d] for r in real_all]
    out["auroc"][d] = {k: auc(real, [r[d] for r in v]) for k, v in res.items() if k != "real"}
    errs = [r[d] for k, v in res.items() if k != "real" for r in v]
    out["auroc"][d]["all_errors"] = auc(real, errs)
    print(f"{d:8s} real median {np.median(real):6.2f} | " + " ".join(f"{k} {v:.2f}" for k, v in out["auroc"][d].items()))
import json
(Path(ROOT) / "reports" / f"movement_dtw_val_diagnostic_{DATA_VARIANT or '15fps'}.json").write_text(json.dumps(out, indent=1))
