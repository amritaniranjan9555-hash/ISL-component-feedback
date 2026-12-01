#!/bin/bash
# Reproduce the post-extraction pipeline (validation -> features -> reference
# bank -> DTW -> checks -> demo). Does NOT run landmark extraction.
#
#   cd <repo root>
#   srun -p rtx --cpus-per-task=4 --mem=8G --time=00:30:00 bash scripts/run_pipeline.sh
#   OVERWRITE=1 srun ... bash scripts/run_pipeline.sh   # rebuild existing features/bank
#
# Steps 1-6 need only NumPy/SciPy/Matplotlib; step 7 (demo from a VIDEO) needs
# OpenCV + MediaPipe, which only load on compute nodes.
set -euo pipefail
cd "$(dirname "$0")/.."
source ~/envs/isl_mp39/bin/activate
OW=""
[ "${OVERWRITE:-0}" = "1" ] && OW="--overwrite"
SIGN="Thank you"
BANK="reference_bank/55_thank_you"

echo "== 0. unit + integration tests";      python -m unittest discover -s tests
echo "== 1. validate raw landmarks";        python scripts/validate_landmarks.py
echo "== 2. clean + features + segmentation (all 190)"; python scripts/extract_features.py --all $OW
echo "== 3. reference bank"
if [ -d "$BANK" ] && [ -z "$OW" ]; then
    echo "   $BANK exists - kept (set OVERWRITE=1 to rebuild)"
else
    python scripts/build_reference_bank.py --sign "$SIGN" $OW
fi
echo "== 4. reference-vs-reference DTW";   python scripts/reference_dtw.py --bank "$BANK"
echo "== 5. cross-sign sanity check";       python scripts/cross_sign_check.py --bank "$BANK" > reports/cross_sign_check_stdout.json
echo "== 6. diagnostic figures";            python scripts/plot_examples.py
echo "== 7. demo (leave-one-out, from video)"
python scripts/demo_compare.py --sign "$SIGN" \
    --video "preprocessed/Greetings/55. Thank you/MVI_9986.mp4"
