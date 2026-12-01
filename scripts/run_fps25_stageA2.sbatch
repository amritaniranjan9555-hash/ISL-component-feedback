#!/bin/bash
#SBATCH --job-name=isl_fps25_A2
#SBATCH --partition=rtx
#SBATCH --qos=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=landmarks_25fps/logs/stageA2_%j.out
# 25 fps re-run, Stage A checks (docs/FPS25_RERUN.md): v1 features, synthetic errors, movement checks A1-A3
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
export ISL_DATA_VARIANT=25fps
set -e
~/envs/isl_mp39/bin/python scripts/extract_features.py --all
~/envs/isl_dl/bin/python scripts/extract_features_v2.py
~/envs/isl_dl/bin/python scripts/generate_synthetic_v2.py
for s in loso6 merged5; do ~/envs/isl_dl/bin/python scripts/validate_movement_dtw.py --scheme $s; done
~/envs/isl_dl/bin/python tools/movement_dtw_val_diagnostic.py
echo STAGE_A_DONE
