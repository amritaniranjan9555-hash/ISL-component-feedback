#!/usr/bin/env python3
"""Baseline B summary: OpenHands SL-GCN vs our TCN (9-way recognition) on the SAME clips, plus
the signer-overlap check (INCLUDE's split is per video, ours holds out whole sessions)."""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports" / "baseline_b"


def key(path):
    p = Path(path)
    return f"{p.parent.name}/{p.stem}"


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def main():
    oh = json.loads((OUT / "openhands_slgcn.json").read_text())
    tcn = json.loads((OUT / "tcn_recognition.json").read_text())
    sessions = {key(r["file_path"]): r["session_id"]
                for r in csv.DictReader(open(ROOT / "reports" / "recording_sessions.csv"))}
    split = ROOT / "downloads/openhands/include_metadata/Train_Test_Split"
    train_g = [key(r["FilePath"]) for r in csv.DictReader(open(split / "train_include.csv")) if r["Category"] == "Greetings"]
    train_sessions = {sessions.get(k) for k in train_g}
    canon = lambda w: "".join(str(w).split()).lower()                       # noqa: E731
    oh_items = {key(x["file"]): x for x in oh["items"] if x["pose_found"]}
    t3 = {key(x["file"]): x for x in tcn["models"]["tcn_v3"]["items"]}
    t4 = {key(x["file"]): x for x in tcn["models"]["tcn_v4"]["items"]}
    common = sorted(set(oh_items) & set(t3) & set(t4))
    rows = []
    for k in common:
        o = oh_items[k]
        rows.append({"clip": k, "session": sessions.get(k), "true": t3[k]["true"],
                     "openhands_9": o["pred_9"], "openhands_263": o["pred_263"],
                     "tcn_v3": t3[k]["pred"], "tcn_v4": t4[k]["pred"],
                     "oh_ok": canon(o["pred_9"]).split(".", 1)[1] == canon(t3[k]["true"]),
                     "oh263_ok": o["pred_263"] == o["word"],
                     "v3_ok": t3[k]["pred"] == t3[k]["true"], "v4_ok": t4[k]["pred"] == t4[k]["true"]})
    n = len(rows)
    res = {}
    for name, f in (("OpenHands SL-GCN, 9-way", "oh_ok"), ("OpenHands SL-GCN, 263-way", "oh263_ok"),
                    ("TCN v3 (reported model), 9-way", "v3_ok"), ("TCN v4 (app model), 9-way", "v4_ok")):
        k = sum(r[f] for r in rows)
        res[name] = {"correct": k, "n": n, "acc": round(k / n, 4), "ci95": wilson(k, n)}
    test_sessions = sorted({r["session"] for r in rows})
    summary = {
        "clips": "our Greetings clips in INCLUDE's official TEST split and usable in our pipeline",
        "n_common": n, "n_openhands_greetings_test": len(oh["items"]),
        "results": res,
        "openhands_full_test_split": oh["full_test_split"],
        "openhands_checkpoint_recorded_acc": round(oh["checkpoint_recorded_best_val_acc_on_test_split"], 4),
        "signer_overlap": {
            "test_clip_sessions": test_sessions,
            "sessions_with_clips_in_openhands_training": sorted(s for s in train_sessions if s),
            "all_test_sessions_seen_by_openhands": all(s in train_sessions for s in test_sessions),
            "note": "INCLUDE splits per video, so OpenHands saw other clips of the same signers/sessions in "
                    "training; each TCN fold never saw the test clip's session (unseen signer).",
        },
        "disagreements": [r for r in rows if not (r["oh_ok"] and r["v3_ok"] and r["v4_ok"])],
        "items": rows,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "items"}, indent=1))


if __name__ == "__main__":
    main()
