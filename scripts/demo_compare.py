#!/usr/bin/env python3
"""
Command-line demonstration: compare one test recording with a sign's
reference bank, component by component.

    # from a video (runs MediaPipe -> compute node only):
    srun -p rtx --cpus-per-task=4 --mem=8G --time=00:20:00 \
      python scripts/demo_compare.py --sign "Thank you" --video path/to/attempt.mp4

    # from an existing landmark file (NumPy only):
    python scripts/demo_compare.py --sign "Thank you" \
      --landmarks "landmarks/Greetings/48. Hello/MVI_0029.npz"

If the test recording is itself one of the references (same source path),
that reference is excluded automatically (leave-one-out).

Output (printed, and saved under demo_outputs/<name>_<timestamp>/):
  number of usable references, closest reference (ranked by MOVEMENT DTW
  only - components are never mixed with weights), per-component DTW
  distances, alignment information, and an alignment figure.

No accuracy / confidence percentage is produced. The only relative figure is
the "reference-variability percentile": the share of references whose own
median distance to the other references is <= the test recording's median
distance to the references. 0-50 = within the typical spread of the
references; 100 = further away than every reference is from its peers.
With 18 references (several probably by the same signer) this is a coarse
indication, not a probability.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from isl.compare import COMPONENTS, DEFAULT_COMPARE_PARAMS, UNITS, compare_hand  # noqa: E402
from isl.landmarks_io import (PROJECT_DIR, load_landmarks, project_path,  # noqa: E402
                              read_inventory, rows_for_sign)
from isl.pipeline import process, to_arrays  # noqa: E402
from isl.reference_bank import bank_dir, hand_quality, load_bank  # noqa: E402


def extract_landmarks_from_video(video, out_dir):
    import batch_extract_landmarks as bel   # needs OpenCV + MediaPipe
    arrays, info, disagreements = bel.extract_video(video, "wrist")
    meta = {"source_path": str(video), "sign_id": "", "sign_name": "", "sign_folder": "",
            "fps": float(info["fps"]), "frame_count": int(info["frame_count"]),
            "width": int(info["width"]), "height": int(info["height"]),
            "hand_assignment": "wrist", "mediapipe_version": info["mediapipe_version"],
            "pose_model": bel.POSE_MODEL.name, "hand_model": bel.HAND_MODEL.name,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "format_version": bel.FORMAT_VERSION}
    path = out_dir / "landmarks.npz"
    bel.save_npz(path, arrays, meta)
    return path


def percentile(value, distribution):
    d = np.array([x for x in distribution if x is not None and np.isfinite(x)])
    if value is None or not len(d):
        return None
    return float(100.0 * (d <= value).mean())


def fmt(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser(description="Compare a recording with a sign's reference bank.")
    ap.add_argument("--sign", required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video")
    src.add_argument("--landmarks")
    ap.add_argument("--bank", help="bank folder (default: reference_bank/<id>_<sign>)")
    ap.add_argument("--out", help="output folder (default: demo_outputs/<name>_<timestamp>)")
    ap.add_argument("--window", type=float, default=DEFAULT_COMPARE_PARAMS["window"])
    args = ap.parse_args()

    rows = rows_for_sign(read_inventory(), args.sign)
    if not rows:
        sys.exit(f"unknown sign {args.sign!r}")
    bank = project_path(args.bank) if args.bank else bank_dir(rows[0]["sign_id"], rows[0]["sign_name"])
    manifest, hs_std, refs = load_bank(bank)
    variability = json.loads((bank / "dtw" / "variability.json").read_text())

    test_path = project_path(args.video or args.landmarks)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = project_path(args.out) if args.out else PROJECT_DIR / "demo_outputs" / f"{test_path.stem}_{stamp}"
    out.mkdir(parents=True, exist_ok=False)

    if args.video:
        print(f"Extracting landmarks from {test_path} ...")
        lm_path = extract_landmarks_from_video(test_path, out)
    else:
        lm_path = test_path
    raw = load_landmarks(lm_path)
    source = str(raw.get("source_path", ""))
    try:
        source_rel = str(Path(source).resolve().relative_to(PROJECT_DIR)) if Path(source).is_absolute() else source
    except ValueError:
        source_rel = source

    clean, feats, segs = process(raw)
    arrays = to_arrays(raw, clean, feats, segs)
    np.savez_compressed(out / "features.npz", **arrays)

    primary, secondary = manifest["primary_hand"], manifest["secondary_hand"]
    hands = [primary] + ([secondary] if manifest["two_handed"] else [])
    params = dict(DEFAULT_COMPARE_PARAMS, window=args.window)
    seg_q = {h: {"labels": segs[h]["labels"], "active_range": segs[h]["active_range"]} for h in hands}

    report = {"sign": manifest["sign_name"], "sign_id": manifest["sign_id"], "bank": str(bank.relative_to(PROJECT_DIR)),
              "test_input": str(test_path), "test_source_path": source_rel,
              "landmarks": str(Path(lm_path)), "compare_params": params, "hands": {}}
    lines = [f"Sign: {manifest['sign_name']} (id {manifest['sign_id']})",
             f"Test recording: {source_rel or test_path}",
             f"Reference bank: {report['bank']}  (primary hand: {primary}, two-handed: {manifest['two_handed']})"]

    for hand in hands:
        role = "primary" if hand == primary else "secondary"
        q = hand_quality(arrays, hand, manifest["criteria"])
        use = [r for r in refs
               if r["entry"]["primary_hand" if role == "primary" else "secondary_hand"]["usable"]
               and r["entry"]["source_path"] != source_rel]
        excluded_self = any(r["entry"]["source_path"] == source_rel for r in refs)
        lines += ["", f"=== {hand.upper()} hand ({role}) ===",
                  f"Test hand quality: active range {q['active_range']}, coverage {q['active_coverage']:.2f}, "
                  f"holds {q['n_holds']}, moves {q['n_moves']}"
                  + ("" if q["usable"] else f"  [WARNING: {'; '.join(q['reasons'])}]"),
                  f"Usable references: {len(use)}" + (" (test recording itself excluded)" if excluded_self else "")]
        results = []
        for r in use:
            res = compare_hand(arrays, seg_q[hand], r["F"], r["seg"][hand], hand, hs_std, params)
            results.append((r, res))

        def dist(res, c):
            return res[c].distance

        hand_rep = {"quality": q, "n_usable_references": len(use), "self_excluded": excluded_self,
                    "per_reference": [], "components": {}}
        for r, res in results:
            hand_rep["per_reference"].append({
                "reference": r["entry"]["source_path"],
                **{c: res[c].as_dict(with_path=(c == "movement")) for c in COMPONENTS}})

        ranked = sorted([(dist(res, "movement"), r, res) for r, res in results
                         if dist(res, "movement") is not None], key=lambda x: x[0])
        if not ranked:
            lines.append("Movement DTW unavailable for every reference "
                         f"({results[0][1]['movement'].status if results else 'no references'}).")
            report["hands"][hand] = hand_rep
            continue
        best_d, best_ref, best_res = ranked[0]
        ref_name = Path(best_ref["entry"]["source_path"]).stem
        lines.append(f"Closest reference (by movement DTW): {best_ref['entry']['source_path']}")
        lines.append("")
        lines.append(f"{'component':12s} {'to closest':>11s} {'median all':>11s} {'best ref':>10s} "
                     f"{'ref spread (p10-p90)':>22s} {'ref-var pct':>11s}  unit")
        var = variability["hands"][role]["components"]
        for c in COMPONENTS:
            vals = [dist(res, c) for _, res in results if dist(res, c) is not None]
            med = float(np.median(vals)) if vals else None
            best_c = min(((dist(res, c), r) for r, res in results if dist(res, c) is not None),
                         key=lambda x: x[0], default=(None, None))
            spread = var[c]["pairwise"]
            pct = percentile(med, var[c]["median_distance_to_other_refs"].values())
            d_closest = best_res[c].distance
            lines.append(f"{c:12s} {fmt(d_closest):>11s} {fmt(med):>11s} "
                         f"{(Path(best_c[1]['entry']['source_path']).stem if best_c[1] else 'n/a'):>10s} "
                         f"{fmt(spread['p10'])+' - '+fmt(spread['p90']):>22s} "
                         f"{('n/a' if pct is None else f'{pct:.0f}'):>11s}  {UNITS[c]}")
            hand_rep["components"][c] = {
                "unit": UNITS[c], "distance_to_closest_movement_ref": d_closest,
                "median_over_references": med, "n_available": len(vals),
                "closest_reference_for_this_component": best_c[1]["entry"]["source_path"] if best_c[1] else None,
                "closest_distance_for_this_component": best_c[0],
                "aligned_to_movement_with_closest_ref": best_res[c].extra.get("aligned_to_movement"),
                "reference_pairwise_spread": spread,
                "reference_variability_percentile_of_median": pct,
                "status_with_closest_ref": best_res[c].status}
        mv = best_res["movement"]
        qa, ra = seg_q[hand]["active_range"], best_ref["seg"][hand]["active_range"]
        fps = float(arrays["fps"])
        dur_q = (qa[1] - qa[0] + 1) / fps if qa else None
        dur_r = (ra[1] - ra[0] + 1) / float(best_ref["F"]["fps"]) if ra else None
        diag = np.mean(np.diff(mv.path, axis=0).sum(axis=1) == 2)
        lines += ["", "Alignment with closest reference (movement DTW):",
                  f"  test active span {qa} = {fmt(dur_q, 2)} s, reference active span {ra} = {fmt(dur_r, 2)} s"
                  + (f" -> test is {dur_q / dur_r:.2f}x the reference duration" if dur_q and dur_r else ""),
                  f"  path length {len(mv.path)} steps, {100 * diag:.0f}% diagonal steps; "
                  f"frames used: test {mv.n_query}, reference {mv.n_ref}",
                  f"  first/last aligned pairs (test frame -> ref frame): "
                  f"{mv.path[:3].tolist()} ... {mv.path[-3:].tolist()}",
                  "  along this alignment: " + ", ".join(
                      f"{c} {fmt(best_res[c].extra.get('aligned_to_movement'))} {UNITS[c]}"
                      for c in ("handshape", "location", "orientation"))]
        hand_rep["closest_reference"] = best_ref["entry"]["source_path"]
        hand_rep["ranking_by_movement"] = [(r["entry"]["source_path"], d) for d, r, _ in ranked]
        hand_rep["alignment"] = {"test_active_range": qa, "reference_active_range": ra,
                                 "test_active_s": dur_q, "reference_active_s": dur_r,
                                 "path": mv.path.tolist(), "step_costs": mv.step_costs.tolist()}
        try:
            from isl.plots import alignment_figure
            fig = out / f"alignment_{hand}_{test_path.stem}_vs_{ref_name}.png"
            alignment_figure(arrays, seg_q[hand], best_ref["F"], best_ref["seg"][hand], hand, mv,
                             (f"test:{test_path.stem}", ref_name), fig, params["window"])
            hand_rep["alignment_figure"] = str(fig.relative_to(PROJECT_DIR))
            lines.append(f"  figure: {hand_rep['alignment_figure']}")
        except Exception as exc:  # plotting must not break the demo
            lines.append(f"  (figure failed: {exc})")
        report["hands"][hand] = hand_rep

    lines += ["", "Notes: distances are average per-frame mismatch along the best DTW alignment "
              "(lower = closer). 'ref spread' = 10th-90th percentile of distances between pairs of "
              "references. 'ref-var pct' = reference-variability percentile (see script docstring); "
              "it is NOT an accuracy or confidence score."]
    text = "\n".join(lines)
    (out / "report.txt").write_text(text + "\n")
    (out / "result.json").write_text(json.dumps(report, indent=1, default=lambda o: o.tolist()
                                                if isinstance(o, np.ndarray) else str(o)))
    print(text)
    print(f"\nSaved: {out.relative_to(PROJECT_DIR)}/ (report.txt, result.json, features.npz, figures)")


if __name__ == "__main__":
    main()
