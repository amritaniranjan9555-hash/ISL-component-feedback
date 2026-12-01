#!/bin/bash
#SBATCH -p rtx
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --array=0-10%4
#SBATCH --qos=general
#SBATCH -o reports/tcn/slurm_eval_%A_%a.out
# Step 5.5 test evaluation (run ONCE, after all training): tasks 0-5 loso6 folds 0-5; 6-10 merged5 folds 0-4
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
if [ "$SLURM_ARRAY_TASK_ID" -lt 6 ]; then SCHEME=loso6; FOLD=$SLURM_ARRAY_TASK_ID; else SCHEME=merged5; FOLD=$((SLURM_ARRAY_TASK_ID-6)); fi
CONFIG=${CONFIG:-configs/tcn_v1.json}
# tcn_v2 final: --export=ALL,CONFIG=configs/tcn_v2.json,EXTRA="--ensemble --calibration platt --tag _ensplatt"
~/envs/isl_dl/bin/python scripts/evaluate_tcn.py --config "$CONFIG" --scheme "$SCHEME" --folds "$FOLD" --seeds 0 1 2 --split test $EXTRA
