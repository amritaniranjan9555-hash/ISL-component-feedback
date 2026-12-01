#!/usr/bin/env python3
"""
Run the deployed tcn_v3 bundle and the DTW re-timed tcn_v4 bundle on app
uploads (app_data/jobs/<id>/landmarks.npz) and print what the learner would
see from each, plus the DTW tempo estimate. No ground truth: the uploads are
assumed to be attempts at the chosen sign. Compute node (MediaPipe-free, but
the feature pipeline imports cv2).

    python tools/compare_bundles_on_jobs.py [job_id ...]
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.service import get_hint_refs  # noqa: E402
from app.settings import app_config  # noqa: E402
from isl.feedback_policy import apply_policy  # noqa: E402
from isl.landmarks_io import load_landmarks  # noqa: E402
from isl.model.infer import Bundle, analyze_landmarks  # noqa: E402

BUNDLES = {"v3": "models/tcn_v3_bundle/manifest.json", "v4_dtw": "models/tcn_v4_bundle/manifest.json"}


def main():
    cfg = app_config()
    bundles = {k: Bundle(ROOT / v) for k, v in BUNDLES.items()}
    jobs = sys.argv[1:] or sorted(p.name for p in (ROOT / "app_data" / "jobs").iterdir()
                                  if (p / "landmarks.npz").exists() and (p / "result.json").exists())
    rows = []
    for j in jobs:
        d = ROOT / "app_data" / "jobs" / j
        res = json.loads((d / "result.json").read_text())
        raw = load_landmarks(d / "landmarks.npz")
        sign = res["sign"]
        v = res.get("video", {})
        print(f"\n== {j}  sign={sign}  file={v.get('filename')}  {v.get('width_in')}x{v.get('height_in')}  "
              f"{v.get('duration_s')} s")
        for name, b in bundles.items():
            a = analyze_landmarks(b, raw, sign)
            pol = apply_policy(a, cfg["policy"], get_hint_refs(cfg))
            comps = {f"{c['hand'][:3]}.{c['component']}": (c.get("decision"), c.get("probability"))
                     for c in pol["components"] if c.get("decision")}
            sc = pol["sign_check"]
            t = a.get("tempo", {})
            print(f"  {name:7s} sign_check={sc['status']} ({sc['probability']:.3f})  " +
                  "  ".join(f"{k}={dcs}({p:.2f})" for k, (dcs, p) in comps.items() if p is not None) +
                  (f"  tempo={t['ratio']:.2f} [{t['status']}]" if t.get("ratio") else ""))
            rows.append({"job": j, "sign": sign, "model": name, "sign_check": sc, "components": comps, "tempo": t})
    out = ROOT / "reports" / "speed" / "v4" / "uploads_v3_vs_v4.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1, default=str))


if __name__ == "__main__":
    main()
