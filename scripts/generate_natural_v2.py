#!/usr/bin/env python3
"""
"Natural variation" samples for tcn_v2 (NumPy only; run on a compute node).

For every usable clip: N small signer-style changes (isl.synthesis_v2.
natural_variant_list), labelled CORRECT. They are used for TRAINING only, and
only if their measured effect is < 1x the fold's natural spread on every
assessed component (decided at load time, isl.model.data). Existing bundles
in dl2_data/synth_v2/ are not touched.

    python scripts/generate_natural_v2.py [--n 10] [--overwrite]
Output: dl2_data/synth_v2_natural/<sign folder>/<stem>.npz (+ manifest.json)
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
from isl.dl2_data import sign_sources  # noqa: E402
from isl.landmarks_io import DL2_ROOT, landmark_path, load_landmarks, read_inventory  # noqa: E402
from isl.pipeline import process  # noqa: E402
from isl.synthesis_v2 import generate_for_clip, natural_variant_list, to_bundle  # noqa: E402

OUT = DL2_ROOT / "synth_v2_natural"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    manifest = {"n_per_clip": args.n, "clips": {}}
    for sign in sorted({r["sign_name"] for r in read_inventory()}):
        items, info = sign_sources(sign)
        two = bool(info["two_handed"])
        for it in items:
            if not it["usable"]:
                continue
            out = OUT / Path(it["file_path"]).parent.name / f"{it['stem']}.npz"
            if out.exists() and not args.overwrite:
                continue
            raw = load_landmarks(landmark_path(it["file_path"]))
            clean, feats, segs = process(raw)
            rng = random.Random(zlib.crc32(("natural:" + it["file_path"]).encode()))
            # the untouched clip is included as "none" so effects can be checked against it
            variants = [("positive", "none", [], None)] + natural_variant_list(two, rng, args.n)
            samples = generate_for_clip(raw, clean, feats, segs, info["primary"], two, rng, variants)
            B = to_bundle(samples)
            B.update(source_path=np.array(it["file_path"]), sign_id=np.array(it["sign_id"]),
                     sign_name=np.array(sign), session=np.array(it["session"]),
                     dominant_hand=np.array(info["primary"]))
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out, **B)
            manifest["clips"][it["file_path"]] = {"sign": sign, "session": it["session"],
                                                  "n_ok": int(len(B["labels"])),
                                                  "skipped": json.loads(str(B["skipped_json"]))}
        print(sign, "done", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(len(manifest["clips"]), "clips;", sum(c["n_ok"] for c in manifest["clips"].values()), "samples")


if __name__ == "__main__":
    main()
