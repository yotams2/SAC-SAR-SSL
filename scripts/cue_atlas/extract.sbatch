#!/bin/bash
#SBATCH --job-name=atlas_extract
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --nice=100
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Cue atlas §1 (Yotam 12-02 23:20): hand-crafted features for all clip sets (CPU only). argv: sets (spatial speech pretrain | all)
set -euo pipefail
source ~/sac-ssamba/env.sh
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "$(date) $(hostname) job $SLURM_JOB_ID"
"$PYTHON" -u ~/SAC-SAR-SSL/scripts/cue_atlas/extract.py "$@"
echo "$(date) done"
