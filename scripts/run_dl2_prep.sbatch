#!/bin/bash
# DL-2 data preparation + rule-based baseline evaluation (NumPy only, CPU).
#   cd <repo root> && sbatch scripts/run_dl2_prep.sbatch
# Full catalogue for "Thank you"; reduced set (one source per session,
# severities 2-3, 4 multi-errors) for the other 8 greetings.
#SBATCH --job-name=isl_dl2prep
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=reports/dl2_prep_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source ~/envs/isl_mp39/bin/activate
python scripts/recover_sessions.py > /dev/null

python scripts/generate_synthetic_errors.py --sign "Thank you"
python scripts/prepare_dtw_pairs.py --synthetic dl2_data/synthetic/55_thank_you --refs-per-attempt 5

DIRS=""
for SIGN in "Hello" "How are you" "Alright" "Good Morning" "Good afternoon" "Good evening" "Good night" "Pleased"; do
    python scripts/generate_synthetic_errors.py --sign "$SIGN" --one-per-session --severities 2 3 --multi 4 \
        --out-suffix _crosssign
done
for D in dl2_data/synthetic/*_crosssign; do
    python scripts/prepare_dtw_pairs.py --synthetic "$D" --refs-per-attempt 5
    DIRS="$DIRS $D"
done

python scripts/evaluate_component_baseline.py --synthetic dl2_data/synthetic/55_thank_you
python scripts/evaluate_component_baseline.py --synthetic $DIRS --out reports/dl2_baseline/cross_sign
echo DONE
