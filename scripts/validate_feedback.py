#!/usr/bin/env python3
"""
End-to-end validation of the feedback prototype on EXISTING videos (no
learner data). Runs every case through the same path as a learner attempt
(scripts/isl_feedback.py:run_attempt -> video conversion -> MediaPipe ->
cleaning/features -> DTW -> scoring -> feedback). Needs a compute node.

    srun -p rtx --cpus-per-task=4 --mem=8G --time=00:30:00 \
        python scripts/validate_feedback.py

Checks
  * all four components reported for every hand; unavailable -> distance None
  * feedback consistent with status/band (no advice for unavailable/unreliable)
  * same input -> identical assessment (reproducibility)
  * a preprocessed reference video passes through unchanged and its landmarks
    equal the stored landmark file (same pipeline as offline)
  * originals (1920x1080, 25 fps .MOV) converted by OpenCV give the same bands
    as their ffmpeg-preprocessed versions (webcam-style input path)
  * existing outputs (raw landmarks, features, reference bank) unchanged
Writes reports/feedback_validation.json and reports/feedback_validation.md;
case outputs in feedback_outputs/validation_<timestamp>/.
"""

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from isl.assess import assess  # noqa: E402
from isl.feedback import ORDER, build_feedback  # noqa: E402
from isl.landmarks_io import PROJECT_DIR, load_landmarks  # noqa: E402
from isl_feedback import run_attempt  # noqa: E402

BANK = PROJECT_DIR / "reference_bank" / "55_thank_you"
PRE = "preprocessed/Greetings"
ORIG = "extracted/Greetings"
CASES = [
    ("known_thank_you", "Known 'Thank you' (leave-one-out)", f"{PRE}/55. Thank you/MVI_9986.mp4", {}),
    ("known_thank_you_2", "Known 'Thank you', other session (leave-one-out)",
     f"{PRE}/55. Thank you/MVI_0058.mp4", {}),
    ("other_sign_alright", "Different sign: Alright", f"{PRE}/50. Alright/MVI_0037.mp4", {}),
    ("other_sign_hello", "Different sign: Hello", f"{PRE}/48. Hello/MVI_0029.mp4", {}),
    ("component_unavailable", "One component unavailable (orientation)",
     f"{PRE}/50. Alright/MVI_9965.mp4", {}),
    ("missing_hand_landmarks", "Missing hand landmarks (excluded low-quality 'Thank you')",
     f"{PRE}/55. Thank you/MVI_0112.mp4", {}),
    ("original_mov_9986", "Original 1080p/25fps .MOV, converted (webcam-style path)",
     f"{ORIG}/55. Thank you/MVI_9986.MOV", {}),
    ("original_mov_0060", "Original .MOV, converted", f"{ORIG}/55. Thank you/MVI_0060.MOV", {}),
    ("original_mov_9949", "Original .MOV, converted", f"{ORIG}/55. Thank you/MVI_9949.MOV", {}),
    ("simulated_webcam", "Simulated webcam capture (record_webcam reading a video file)",
     f"{PRE}/55. Thank you/MVI_9986.mp4", {"record": True}),
]


def tree_hash(paths):
    h = hashlib.sha256()
    n = 0
    for p in sorted(paths):
        h.update(str(p.relative_to(PROJECT_DIR)).encode())
        h.update(p.read_bytes())
        n += 1
    return h.hexdigest(), n


def snapshot():
    return {
        "raw_landmarks": tree_hash(list((PROJECT_DIR / "landmarks").rglob("*.npz"))),
        "features": tree_hash(list((PROJECT_DIR / "features").rglob("*.npz"))),
        "reference_bank": tree_hash([p for p in BANK.rglob("*") if p.is_file()
                                     and p.name != "scoring_calibration.json"]),
    }


def consistency_errors(result, fb):
    errs = []
    for hand, h in result["hands"].items():
        if set(h["components"]) != set(ORDER):
            errs.append(f"{hand}: not all four components reported")
        for item in fb["hands"][hand]["components"]:
            s = h["components"][item["component"]]
            tag = f"{hand}/{item['component']}"
            if s["status"] == "unavailable" and (s["distance"] is not None or s["band"] is not None):
                errs.append(f"{tag}: unavailable but has a distance/band")
            if s["status"] in ("unavailable", "unreliable") and (item["message"] or item["hints"]):
                errs.append(f"{tag}: feedback given for {s['status']} component")
            if s["status"] == "assessed":
                if not s["distance"] or s["distance"] <= 0:
                    errs.append(f"{tag}: assessed with non-positive distance")
                if s["band"] == "close" and ("close" not in item["message"] or item["hints"]):
                    errs.append(f"{tag}: close band but message/hints inconsistent")
                if s["band"] == "within" and "similar" not in item["message"]:
                    errs.append(f"{tag}: within band but message inconsistent")
                if s["band"] == "outside" and ("close" in item["message"] or "similar" in item["message"]):
                    errs.append(f"{tag}: outside band but message says close/similar")
    return errs


def main():
    before = snapshot()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = PROJECT_DIR / "feedback_outputs" / f"validation_{stamp}"
    report = {"timestamp": stamp, "cases": {}, "snapshot_before": before}
    for key, title, path, opts in CASES:
        out = base / key
        if opts.get("record"):
            result, fb, _ = run_attempt("Thank you", BANK, out, record=True, camera=str(PROJECT_DIR / path),
                                        seconds=10.0, preview=False,
                                        exclude_source="preprocessed/Greetings/55. Thank you/MVI_9986.mp4",
                                        verbose=False)
        else:
            result, fb, _ = run_attempt("Thank you", BANK, out, video=path, verbose=False)
        # reproducibility: re-assess the saved landmarks
        again, _ = assess(load_landmarks(out / "landmarks.npz"), BANK,
                          exclude_source=result["excluded_source"], input_label=result["input"])
        same = json.dumps(again, sort_keys=True) == json.dumps(
            {k: v for k, v in result.items() if k != "run"}, sort_keys=True)
        case = {"title": title, "input": path, "output_dir": str(out.relative_to(PROJECT_DIR)),
                "video": result["run"].get("video"), "recording": result["run"].get("recording"),
                "excluded_source": result["excluded_source"], "reproducible": same,
                "consistency_errors": consistency_errors(result, fb),
                "capture_notes": fb["capture_notes"], "hands": {}}
        for hand, h in result["hands"].items():
            case["hands"][hand] = {
                "role": h["role"], "n_refs": h["n_usable_references"], "self_excluded": h["self_excluded"],
                "quality_coverage": h["quality"]["active_coverage"],
                "components": {c: {k: h["components"][c][k] for k in
                                   ("status", "band", "distance", "reference_percentile", "reason")}
                               for c in ORDER},
                "feedback": [(i["component"], i["message"] or i["not_assessed"], i["hints"])
                             for i in fb["hands"][hand]["components"]]}
        # same-pipeline check for a preprocessed reference video
        if path.startswith(PRE) and not opts.get("record"):
            stored = load_landmarks(PROJECT_DIR / ("landmarks/Greetings/" + path.split(PRE + "/")[1]).replace(".mp4", ".npz"))
            new = load_landmarks(out / "landmarks.npz")
            case["landmarks_identical_to_stored"] = all(
                np.array_equal(stored[k], new[k], equal_nan=True)
                for k in ("pose", "left_hand", "right_hand", "left_hand_world", "right_hand_world",
                          "left_present", "right_present"))
        report["cases"][key] = case
        print(f"[{key}] reproducible={same} errors={len(case['consistency_errors'])}")

    # converted originals vs their preprocessed versions: same bands?
    from isl.landmarks_io import load_landmarks as LL
    agreement = {}
    for key in ("original_mov_9986", "original_mov_0060", "original_mov_9949"):
        stem = report["cases"][key]["input"].split("/")[-1].replace(".MOV", "")
        pre_raw = LL(PROJECT_DIR / f"landmarks/Greetings/55. Thank you/{stem}.npz")
        pre_res, _ = assess(pre_raw, BANK)
        conv = report["cases"][key]["hands"]
        rows = {}
        for hand in conv:
            for c in ORDER:
                a = conv[hand]["components"][c]
                b = pre_res["hands"][hand]["components"][c]
                rows[f"{hand}/{c}"] = {"converted": [a["status"], a["band"], a["distance"]],
                                       "preprocessed": [b["status"], b["band"], b["distance"]],
                                       "same_band": (a["status"], a["band"]) == (b["status"], b["band"])}
        agreement[stem] = rows
    report["converted_vs_preprocessed"] = agreement
    report["snapshot_after"] = snapshot()
    report["existing_outputs_unchanged"] = report["snapshot_after"] == before

    (PROJECT_DIR / "reports").mkdir(exist_ok=True)
    (PROJECT_DIR / "reports" / "feedback_validation.json").write_text(json.dumps(report, indent=1, default=str))
    md = [f"# Feedback prototype validation ({stamp})", "",
          f"Existing outputs unchanged (raw landmarks, features, reference bank hashes): "
          f"**{report['existing_outputs_unchanged']}**", ""]
    for key, c in report["cases"].items():
        md += [f"## {c['title']}", f"Input: `{c['input']}` → `{c['output_dir']}`  ",
               f"Reproducible: **{c['reproducible']}** · consistency errors: **{len(c['consistency_errors'])}**"
               + (f" · landmarks identical to stored: **{c['landmarks_identical_to_stored']}**"
                  if "landmarks_identical_to_stored" in c else "")
               + (f" · converted: {c['video'].get('converted')}" if c.get("video") else ""), ""]
        for hand, h in c["hands"].items():
            md.append(f"**{hand}** ({h['role']}, {h['n_refs']} refs{', self excluded' if h['self_excluded'] else ''},"
                      f" coverage {h['quality_coverage']:.2f})")
            md.append("")
            md.append("| component | status | band | distance | ref pct | feedback |")
            md.append("|---|---|---|---|---|---|")
            for (comp, msg, hints) in h["feedback"]:
                s = h["components"][comp]
                d = "–" if s["distance"] is None else f"{s['distance']:.3f}"
                p = "–" if s["reference_percentile"] is None else f"{s['reference_percentile']:.0f}"
                txt = msg + ("" if not hints else " — " + " / ".join(hints))
                md.append(f"| {comp} | {s['status']} | {s['band'] or '–'} | {d} | {p} | {txt} |")
            md.append("")
        if c["capture_notes"]:
            md += [f"Notes: {' '.join(c['capture_notes'])}", ""]
        if c["consistency_errors"]:
            md += ["Errors: " + "; ".join(c["consistency_errors"]), ""]
    md += ["## Converted original .MOV vs ffmpeg-preprocessed version (same recording)", ""]
    for stem, rows in agreement.items():
        same = sum(r["same_band"] for r in rows.values())
        md.append(f"- {stem}: same status+band in {same}/{len(rows)} hand-components; "
                  + ", ".join(f"{k}: {r['converted'][1] or r['converted'][0]} vs {r['preprocessed'][1] or r['preprocessed'][0]}"
                              for k, r in rows.items() if not r["same_band"]))
    (PROJECT_DIR / "reports" / "feedback_validation.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    ok = (report["existing_outputs_unchanged"] and all(c["reproducible"] and not c["consistency_errors"]
                                                       for c in report["cases"].values()))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
