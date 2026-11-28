#!/bin/bash
#SBATCH --job-name=d2_ceiling
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=3:00:00
#SBATCH --nice=100
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Phase 0 D2 (Yotam 11-28, data only): target predictability ceiling, two noise draws per clip (code/data_generation/d2_ceiling.py).
set -euo pipefail
source ~/sac-ssamba/env.sh
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local}"
cd "${SLURM_SUBMIT_DIR:-$(pwd)}/code/data_generation"
$PYTHON -u d2_ceiling.py "$@"
echo "$(date) done"
