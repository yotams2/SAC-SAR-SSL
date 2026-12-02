#!/bin/bash
#SBATCH --job-name=atlas_tcues
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=6:00:00
#SBATCH --nice=100
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Cue atlas: training-code cues (SAC-5, eGeMAPS-18) for every atlas set (CPU). argv: sets | all
set -euo pipefail
source ~/sac-ssamba/env.sh
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "$(date) $(hostname) job $SLURM_JOB_ID"
"$PYTHON" -u ~/SAC-SAR-SSL/scripts/cue_atlas/train_cues.py "$@"
echo "$(date) done"
