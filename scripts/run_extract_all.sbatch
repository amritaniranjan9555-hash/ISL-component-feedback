#!/bin/bash
# Batch landmark extraction for every video in inventory.csv.
# Submit from the project folder AFTER the 5-video test has been checked:
#     cd <repo root> && sbatch scripts/run_extract_all.sbatch
# Already-extracted videos are skipped, so it is safe to resubmit after a failure.
#SBATCH --job-name=isl_landmarks
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=landmarks/logs/slurm_%j.out

cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source ~/envs/isl_mp39/bin/activate
python scripts/batch_extract_landmarks.py --all
