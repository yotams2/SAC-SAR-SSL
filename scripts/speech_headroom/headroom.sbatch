#!/bin/bash
#SBATCH --job-name=sh_headroom
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=16:00:00
#SBATCH --nice=100
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Speech headroom (Yotam 12-07 09:35): args BASE (c2|gramt) TASK (sc2|sid|iemocap) VARIANT (full|pca|alone). CPU only.
set -euo pipefail
source ~/sac-ssamba/env.sh
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
echo "$(date) $(hostname) job $SLURM_JOB_ID args $* smoke=${SMOKE:-0}"
/scratch200/yotams2/venvs/sac/bin/python -u ~/SAC-SAR-SSL/scripts/speech_headroom/headroom.py "$@"
echo "$(date) done"
