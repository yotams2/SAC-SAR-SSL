#!/bin/bash
#SBATCH --job-name=d4_topk
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=2:00:00
#SBATCH --nice=100
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Phase 0 D4 (Yotam 11-28, no training): top-k PCA views of the A′-pad / A′ / dry-speech teachers (code/d4_topk.py).
set -euo pipefail
source ~/sac-ssamba/env.sh
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local}"
cd "${SLURM_SUBMIT_DIR:-$(pwd)}/code"
$PYTHON -u d4_topk.py "$@"
echo "$(date) done"
