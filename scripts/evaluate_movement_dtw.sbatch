#!/bin/bash
#SBATCH -p rtx
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:30:00
#SBATCH --array=0-1
#SBATCH --qos=general
#SBATCH -o reports/movement_dtw/slurm_eval_%A_%a.out
# DTW movement scorer evaluation (protocol: docs/HYBRID_DTW_TCN.md section 3); task 0 loso6, task 1 merged5
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
SCHEMES=(loso6 merged5)
~/envs/isl_dl/bin/python scripts/evaluate_movement_dtw.py --scheme "${SCHEMES[$SLURM_ARRAY_TASK_ID]}"
