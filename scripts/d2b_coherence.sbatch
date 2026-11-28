#!/bin/bash
#SBATCH --job-name=d2b_coherence
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=1:30:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# P2 amendment check (Yotam 11-28, data only): clip-target variants V4 / V2 / V3 (code/data_generation/d2b_coherence.py).
set -euo pipefail
source ~/sac-ssamba/env.sh
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local}"
cd "${SLURM_SUBMIT_DIR:-$(pwd)}/code/data_generation"
$PYTHON -u d2b_coherence.py "$@"
echo "$(date) done"
