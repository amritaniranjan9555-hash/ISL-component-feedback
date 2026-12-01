#!/bin/bash
#SBATCH -p rtx
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --array=0-10%4
#SBATCH --qos=general
#SBATCH -o reports/tcn/slurm_train_%A_%a.out
# tasks 0-5: loso6 folds 0-5; tasks 6-10: merged5 folds 0-4; 3 seeds each
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
if [ "$SLURM_ARRAY_TASK_ID" -lt 6 ]; then SCHEME=loso6; FOLD=$SLURM_ARRAY_TASK_ID; else SCHEME=merged5; FOLD=$((SLURM_ARRAY_TASK_ID-6)); fi
CONFIG=${CONFIG:-configs/tcn_v1.json}
~/envs/isl_dl/bin/python scripts/train_tcn.py --config "$CONFIG" --scheme "$SCHEME" --folds "$FOLD" --seeds 0 1 2
