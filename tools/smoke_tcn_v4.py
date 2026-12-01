"""Smoke check for tcn_v4 data: v3 movement label counts per split (fold given)."""
import sys, collections
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from isl.model import data
from isl.synthesis_v2 import TARGETS
k = int(sys.argv[1]) if len(sys.argv) > 1 else 5
clips = data.load_clips()
fd = data.build_fold(clips, "loso6", k, "v3", dtw_retime=True)
i = TARGETS.index("dominant.movement")
for split in ("train", "val", "test"):
    c = collections.Counter(it["status"][i] for it in fd[split])
    print(split, dict(c), "w>0:", sum(it["w"][i] > 0 for it in fd[split]), "y=1:", sum(it["y"][i] > 0 for it in fd[split]))
print(fd["retime_counts"])
