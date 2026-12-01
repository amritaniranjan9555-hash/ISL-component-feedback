#!/usr/bin/env python3
"""
Synthetic component errors v2 for ALL 9 signs (NumPy only; run on a compute node).

For every usable clip (the same usability rule as the reference bank,
isl.dl2_data.sign_sources) all variants of isl.synthesis_v2.variant_list are
generated: 3 positives (untouched, 2 time warps), single-component errors on
the dominant hand at 3 severities, non-dominant-hand errors for the two-handed
signs, and 6 multi-error samples. Labels are FOLD-INDEPENDENT; which samples
are train / val / test depends only on the SOURCE clip's session, decided at
load time from configs/folds_<scheme>.json. Label quality (ambiguity) is
computed per fold from spreads fitted on that fold's TRAINING clips only.

Outputs (never overwrites without --overwrite; raw landmarks only read):
    dl2_data/synth_v2/<sign folder>/<stem>.npz     one bundle per source clip
    dl2_data/synth_v2/manifest.json                clips, counts, skipped variants
    dl2_data/synth_v2/spreads_<scheme>.json         per fold, sign, role

    python scripts/generate_synthetic_v2.py [--sign "Thank you"] [--overwrite]
"""

import argparse
import json
import random
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from isl.dl2_data import reference_spread, sign_sources  # noqa: E402
from isl.features_v2 import role_hands  # noqa: E402
from isl.folds import load_folds  # noqa: E402
from isl.landmarks_io import DL2_ROOT, landmark_path, load_landmarks, read_inventory  # noqa: E402
from isl.pipeline import process  # noqa: E402
from isl.synthesis_v2 import generate_for_clip, to_bundle  # noqa: E402

OUT = DL2_ROOT / "synth_v2"
SCHEMES = ("loso6", "merged5")


def fold_spreads(items, dominant, folds_def):
    """{fold: {role: spread}} from the fold's TRAINING usable clips of one sign."""
    out = {}
    for f in folds_def["folds"]:
        train = [i for i in items if i["usable"] and f["role"][i["file_path"]] == "train"]
        out[str(f["fold"])] = {}
        for role, hand in role_hands(dominant).items():
            try:
                out[str(f["fold"])][role] = reference_spread(train, hand) if len(train) >= 3 else None
            except Exception as exc:           # e.g. too few holds for that hand
                out[str(f["fold"])][role] = None
                print(f"  spread fold {f['fold']} {role}: {type(exc).__name__}: {exc}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sign")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    signs = sorted({r["sign_name"] for r in read_inventory()})
    if args.sign:
        signs = [s for s in signs if s.lower() == args.sign.lower()]
    folds = {s: load_folds(ROOT / "configs" / f"folds_{s}.json") for s in SCHEMES}
    manifest_path = OUT / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"clips": {}, "signs": {}}
    spreads = {s: (json.loads((OUT / f"spreads_{s}.json").read_text()) if (OUT / f"spreads_{s}.json").exists()
                   else {}) for s in SCHEMES}
    for sign in signs:
        items, info = sign_sources(sign)
        dominant = info["primary"]
        two_handed = bool(info["two_handed"])
        print(f"{sign}: {sum(i['usable'] for i in items)}/{len(items)} usable, dominant={dominant}, "
              f"two_handed={two_handed}", flush=True)
        manifest["signs"][sign] = {"dominant": dominant, "two_handed": two_handed,
                                   "usable": sum(i["usable"] for i in items), "clips": len(items)}
        for s in SCHEMES:
            spreads[s][sign] = fold_spreads(items, dominant, folds[s])
        for it in items:
            out = OUT / Path(it["file_path"]).parent.name / f"{it['stem']}.npz"
            entry = {"sign": sign, "session": it["session"], "usable": it["usable"],
                     "bundle": str(out.relative_to(ROOT))}
            if not it["usable"]:
                entry.update(status="not used: source clip not usable")
                manifest["clips"][it["file_path"]] = entry
                continue
            if out.exists() and not args.overwrite:
                manifest["clips"].setdefault(it["file_path"], dict(entry, status="exists"))
                continue
            raw = load_landmarks(landmark_path(it["file_path"]))
            clean, feats, segs = process(raw)
            rng = random.Random(zlib.crc32(it["file_path"].encode()))     # deterministic per clip
            samples = generate_for_clip(raw, clean, feats, segs, dominant, two_handed, rng)
            B = to_bundle(samples)
            B.update(source_path=np.array(it["file_path"]), sign_id=np.array(it["sign_id"]),
                     sign_name=np.array(sign), session=np.array(it["session"]),
                     dominant_hand=np.array(dominant))
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(out.stem + ".partial.npz")
            np.savez_compressed(tmp, **B)
            tmp.replace(out)
            n_ok = int(len(B["labels"]))
            entry.update(status="ok", n_samples=n_ok, n_skipped=len(samples) - n_ok,
                         skipped=json.loads(str(B["skipped_json"])))
            manifest["clips"][it["file_path"]] = entry
            print(f"  {it['stem']} ({it['session']}): {n_ok} samples, {len(samples) - n_ok} skipped", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for s in SCHEMES:
        (OUT / f"spreads_{s}.json").write_text(json.dumps(spreads[s], indent=1))
    ok = [c for c in manifest["clips"].values() if c.get("status") in ("ok", "exists")]
    manifest["totals"] = {"source_clips": len(ok), "samples": sum(c.get("n_samples", 0) for c in ok),
                          "skipped_variants": sum(c.get("n_skipped", 0) for c in ok)}
    manifest_path.write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest["totals"]))


if __name__ == "__main__":
    main()
