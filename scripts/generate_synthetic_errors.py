#!/usr/bin/env python3
"""
Generate synthetic component-error attempts (and untouched / time-warped
positives) from usable reference recordings of one sign. NumPy only.

    # small diagnostic sample + figures (inspect before scaling up):
    python scripts/generate_synthetic_errors.py --sign "Thank you" --diagnostic
    # full catalogue for every usable recording of the sign:
    python scripts/generate_synthetic_errors.py --sign "Thank you"

Raw landmarks are only read. Output (refuses to overwrite without --overwrite):
    dl2_data/synthetic/<sign_id>_<slug>/<source stem>/<attempt_id>.npz
    dl2_data/synthetic/<sign_id>_<slug>/manifest.csv
    dl2_data/synthetic/<sign_id>_<slug>/diagnostic/*.png      (--diagnostic)
Each .npz has the same keys as features/... files, plus:
    label_<component> (int 0/1), severity_<component> (0..3),
    modified_<component> (T,) bool   frames changed for that component
    spec_json, effects_json, attempt_id, source_path, source_session,
    target_hand, kind ("positive" | "single" | "multi")
See dl2_data/SCHEMA.md.
"""

import argparse
import csv
import json
import random
import re
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from isl.cleaning import clean_sequence  # noqa: E402
from isl.dl2_data import AMBIGUITY_RATIO, effect_ratios, reference_spread, sign_sources  # noqa: E402
from isl.landmarks_io import PROJECT_DIR, landmark_path, load_landmarks  # noqa: E402
from isl.synthetic import (CATALOGUE, COMPONENTS, POSITIVE_AUGMENTATIONS, SEVERITY_NAMES,  # noqa: E402
                           apply_errors, apply_time_warp, recompute, spec)

OUT_ROOT = PROJECT_DIR / "dl2_data" / "synthetic"
MANIFEST_COLS = (["attempt_id", "sign_id", "sign_name", "source_path", "source_session", "target_hand",
                  "kind", "types", "n_frames", "status", "ambiguous", "side_effects", "notes", "spec_json"]
                 + [f"label_{c}" for c in COMPONENTS] + [f"severity_{c}" for c in COMPONENTS]
                 + [f"effect_{c}" for c in COMPONENTS] + ["file"])


def _rel(p):
    """Path relative to the project if inside it, else absolute."""
    try:
        return str(Path(p).resolve().relative_to(PROJECT_DIR))
    except ValueError:
        return str(Path(p).resolve())


def variant_specs(rng, severities, n_multi):
    out = []
    for name, params in POSITIVE_AUGMENTATIONS:
        tag = "none" if name == "none" else f"timewarp{params['factor']}"
        out.append(("positive", tag, [], params if name == "time_warp" else None))
    for comp, types in CATALOGUE.items():
        for ttype, _ in types:
            for s in severities:
                out.append(("single", f"{comp}-{ttype}-s{s}", [spec(comp, ttype, s)], None))
    for k in range(n_multi):
        comps = rng.sample(list(COMPONENTS), rng.choice([2, 2, 3]))
        specs = []
        for c in sorted(comps, key=COMPONENTS.index):
            ttype = rng.choice([t for t, _ in CATALOGUE[c] if t not in ("straighten_fingers", "repeat")])
            specs.append(spec(c, ttype, rng.choice([2, 3])))
        out.append(("multi", f"multi{k:02d}-" + "+".join(f"{s['component'][:3]}.{s['type']}.s{s['severity']}"
                                                         for s in specs), specs, None))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sign", required=True)
    ap.add_argument("--diagnostic", action="store_true",
                    help="2 sources, severity 2 only, 3 multi-error examples, with figures")
    ap.add_argument("--sources", type=int, default=None, help="limit number of source recordings")
    ap.add_argument("--severities", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--multi", type=int, default=8, help="multi-component examples per source")
    ap.add_argument("--one-per-session", action="store_true",
                    help="use only the first usable recording of each session as a source")
    ap.add_argument("--out-suffix", default="", help="suffix for the default output folder name")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    items, roles = sign_sources(args.sign)
    sign_id, sign_name = items[0]["sign_id"], items[0]["sign_name"]
    slug = f"{sign_id}_" + re.sub(r"[^a-z0-9]+", "_", sign_name.lower()).strip("_")
    out = Path(args.out) if args.out else OUT_ROOT / (slug + ("_diagnostic" if args.diagnostic else "")
                                                       + args.out_suffix)
    if out.exists():
        if not args.overwrite:
            sys.exit(f"{out} exists; use --overwrite")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    hand = roles["primary"]
    usable = [i for i in items if i["usable"]]
    sources = usable
    severities, n_multi = args.severities, args.multi
    if args.diagnostic:
        # one source from each of two different sessions
        seen, sources = set(), []
        for i in usable:
            if i["session"] not in seen:
                sources.append(i)
                seen.add(i["session"])
            if len(sources) == 2:
                break
        severities, n_multi = [2], 3
    if args.one_per_session and not args.diagnostic:
        seen, picked = set(), []
        for i in sources:
            if i["session"] not in seen:
                picked.append(i)
                seen.add(i["session"])
        sources = picked
    if args.sources:
        sources = sources[:args.sources]
    print(f"Sign {sign_name}: primary hand {hand}, {len(usable)} usable of {len(items)}; "
          f"generating from {len(sources)} sources")

    rows = []
    rng = random.Random(args.seed)
    for src in sources:
        raw = load_landmarks(landmark_path(src["file_path"]))
        clean = clean_sequence(raw)
        feats0, segs0, arrays0 = recompute(raw, clean)
        # the recomputed source must equal the stored feature file
        assert np.array_equal(arrays0[f"handshape_{hand}"], src["F"][f"handshape_{hand}"], equal_nan=True)
        labels0 = segs0[hand]["labels"]
        ar0 = segs0[hand]["active_range"]
        refs = [r for r in usable if r["session"] != src["session"]]
        spread = reference_spread(refs, hand)
        (out / src["stem"]).mkdir()
        diag = []
        for kind, tag, specs, warp in variant_specs(random.Random(rng.random()), severities, n_multi):
            attempt_id = f"{slug}/{src['stem']}/{tag}"
            row = {"attempt_id": attempt_id, "sign_id": sign_id, "sign_name": sign_name,
                   "source_path": src["file_path"], "source_session": src["session"], "target_hand": hand,
                   "kind": kind, "types": "+".join(f"{s['component']}:{s['type']}" for s in specs) or tag,
                   "spec_json": json.dumps(specs if specs else ({"time_warp": warp} if warp else {}))}
            try:
                if kind == "positive":
                    c = apply_time_warp(clean, warp["factor"]) if warp else clean
                    masks = {comp: np.zeros(c["T"], bool) for comp in COMPONENTS}
                    notes = []
                else:
                    c, masks, notes = apply_errors(raw, clean, hand, specs, labels0, ar0)
                feats, segs, arrays = recompute(raw, c)
                eff = effect_ratios(arrays0, arrays, hand, spread)
                lab = {comp: int(any(s["component"] == comp for s in specs)) for comp in COMPONENTS}
                sev = {comp: max([s["severity"] for s in specs if s["component"] == comp], default=0)
                       for comp in COMPONENTS}
                targeted = [comp for comp in COMPONENTS if lab[comp]]
                ambiguous = any(eff[comp] is None or eff[comp] < AMBIGUITY_RATIO for comp in targeted)
                side = [comp for comp in COMPONENTS if not lab[comp] and eff[comp] is not None
                        and eff[comp] >= AMBIGUITY_RATIO]
                for comp in COMPONENTS:
                    arrays[f"label_{comp}"] = np.array(lab[comp])
                    arrays[f"severity_{comp}"] = np.array(sev[comp])
                    arrays[f"modified_{comp}"] = masks[comp]
                arrays.update({"spec_json": np.array(row["spec_json"]), "effects_json": np.array(json.dumps(eff)),
                               "attempt_id": np.array(attempt_id), "source_session": np.array(src["session"]),
                               "target_hand": np.array(hand), "kind": np.array(kind)})
                fname = out / src["stem"] / f"{tag}.npz"
                np.savez_compressed(fname, **arrays)
                row.update({"n_frames": c["T"], "status": "ok", "ambiguous": ambiguous,
                            "side_effects": "+".join(side), "notes": "; ".join(notes),
                            "file": _rel(fname),
                            **{f"label_{k}": v for k, v in lab.items()},
                            **{f"severity_{k}": v for k, v in sev.items()},
                            **{f"effect_{k}": ("" if v is None else round(v, 3)) for k, v in eff.items()}})
                diag.append((tag, c, eff))
            except Exception as exc:
                row.update({"status": f"failed: {type(exc).__name__}: {exc}"})
            rows.append(row)

        if args.diagnostic:
            from isl.dl2_plots import effect_heatmap, skeleton_grid, trajectory_grid
            d = out / "diagnostic"
            d.mkdir(exist_ok=True)
            pick = lambda pref: [(t, c) for t, c, _ in diag if t.startswith(pref)]  # noqa: E731
            trajectory_grid(clean, pick("location") + pick("movement") + pick("positive") + pick("none")
                            + pick("timewarp"), hand, ar0, d / f"{src['stem']}_trajectories.png",
                            f"{sign_name} / {src['stem']} ({src['session']}): palm path, {hand} hand")
            holds = [t for t in range(ar0[0], ar0[1] + 1) if labels0[t] == "hold"]
            frame = holds[0] if holds else (ar0[0] + ar0[1]) // 2
            skeleton_grid(clean, pick("handshape") + pick("orientation"), hand, frame,
                          d / f"{src['stem']}_hands_frame{frame}.png",
                          f"{sign_name} / {src['stem']}: {hand} hand world landmarks at frame {frame}")
            effect_heatmap([t for t, _, _ in diag], [e for _, _, e in diag], list(COMPONENTS),
                           d / f"{src['stem']}_effects.png",
                           f"{src['stem']}: measured effect per component (x natural spread)")

    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in MANIFEST_COLS})
    ok = [r for r in rows if r["status"] == "ok"]
    print(f"Attempts: {len(rows)} ({len(ok)} ok, {len(rows) - len(ok)} failed); "
          f"ambiguous {sum(1 for r in ok if r['ambiguous'])}; with side effects "
          f"{sum(1 for r in ok if r['side_effects'])}")
    for r in rows:
        if r["status"] != "ok":
            print("  FAILED", r["attempt_id"], r["status"])
    print(f"Output: {_rel(out)}")


if __name__ == "__main__":
    main()
