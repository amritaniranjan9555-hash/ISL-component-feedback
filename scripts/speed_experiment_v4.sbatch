#!/bin/bash
#SBATCH -p rtx
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=03:00:00
#SBATCH --qos=general
#SBATCH -o reports/speed/v4/slurm_%j.out
# Experiment 0 repeated with the DTW re-timed tcn_v4 bundle (validation session S1 only)
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
~/envs/isl_dl/bin/python scripts/speed_experiment.py --config configs/speed_experiment_v4.json --out reports/speed/v4
