"""Diagnostic: does the DTW tempo ratio (isl/tempo.py, via analyze_landmarks) track known speed changes?
Fold-5 TRAINING sessions (S2-S5) only, template source clips excluded. Nearest-frame time warping of the
raw landmarks (missing frames stay missing). No model or threshold changes."""
import csv, json, sys
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from isl.landmarks_io import load_landmarks
from isl.model.infer import Bundle, analyze_landmarks

ROOT = str(__import__("pathlib").Path(__file__).resolve().parent.parent) + "/"
b = Bundle(ROOT + "models/tcn_v4_bundle/manifest.json")
tpl_src = set(b.manifest["templates"]["sources"].values())
rows = [r for r in csv.DictReader(open(ROOT + "reports/recording_sessions.csv"))
        if r["session_id"] in ("S2", "S3", "S4", "S5") and r["file_path"] not in tpl_src]
FACTORS = [0.5, 0.67, 0.8, 1.0, 1.25, 1.5, 2.0]
per_sign = {}
for r in rows:
    per_sign.setdefault(r["sign_folder"], []).append(r)
out = []
for folder, rs in sorted(per_sign.items()):
    sign = folder.split(". ", 1)[1]
    for r in rs[:6]:
        p = ROOT + r["file_path"].replace("preprocessed", "landmarks").replace(".mp4", ".npz")
        raw = load_landmarks(p)
        T = len(raw["pose_present"])
        res = {"clip": r["file_path"], "sign": sign, "session": r["session_id"], "ratios": {}}
        for f in FACTORS:
            Tn = max(2, int(round(T * f)))
            idx = np.round(np.linspace(0, T - 1, Tn)).astype(int)
            w = {k: (v[idx] if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == T else v)
                 for k, v in raw.items()}
            try:
                a = analyze_landmarks(b, w, sign)
                res["ratios"][str(f)] = a["tempo"]["ratio"]
            except Exception as e:
                res["ratios"][str(f)] = None
        out.append(res)
        print(sign, r["session_id"], {k: (None if v is None else round(v, 2)) for k, v in res["ratios"].items()}, flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)

# summary
def stat(f):
    v = [o["ratios"][str(f)] / o["ratios"]["1.0"] for o in out
         if o["ratios"].get(str(f)) and o["ratios"].get("1.0")]
    return np.median(v), np.percentile(v, 10), np.percentile(v, 90), len(v)
print("\nfactor  median(ratio/ratio@1)  p10  p90  n")
for f in FACTORS:
    m, lo, hi, n = stat(f)
    print(f"{f:5}  {m:.2f}  {lo:.2f}  {hi:.2f}  {n}")
r1 = [o["ratios"]["1.0"] for o in out if o["ratios"].get("1.0")]
print("natural ratio at x1.0: median %.2f p10 %.2f p90 %.2f; outside [0.67,1.5]: %d/%d" % (
    np.median(r1), np.percentile(r1, 10), np.percentile(r1, 90),
    sum(1 for x in r1 if x < 0.67 or x > 1.5), len(r1)))
mono = sum(1 for o in out if all(o["ratios"].get(str(f)) for f in FACTORS) and
           all(o["ratios"][str(FACTORS[i])] <= o["ratios"][str(FACTORS[i + 1])] + 1e-9 for i in range(len(FACTORS) - 1)))
print("clips with monotone ratio over factors:", mono, "/", len(out))
for f, want in ((0.5, "too_fast"), (2.0, "too_slow")):
    v = [o["ratios"].get(str(f)) for o in out]
    ok = sum(1 for x in v if x is not None and ((x < 0.67) if want == "too_fast" else (x > 1.5)))
    print(f"x{f}: classified {want}: {ok}/{sum(1 for x in v if x is not None)}")
