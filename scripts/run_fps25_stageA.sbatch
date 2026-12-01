#!/bin/bash
#SBATCH --job-name=isl_fps25
#SBATCH --partition=rtx
#SBATCH --qos=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=03:00:00
#SBATCH --output=landmarks_25fps/logs/slurm_%j.out
# 25 fps re-run, Stage A: convert originals at 25 fps (same size), then extract landmarks (unchanged script)
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
~/envs/isl_mp39/bin/python scripts/make_preprocessed_25fps.py || exit 1
~/envs/isl_mp39/bin/python scripts/batch_extract_landmarks.py --inventory inventory_25fps.csv --out-root landmarks_25fps --all
