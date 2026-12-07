#!/bin/bash
#SBATCH --job-name=pinna_smoke
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --nice=100
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
set -euo pipefail
source ~/sac-ssamba/env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4
echo "$(date) $(hostname) job $SLURM_JOB_ID"
/scratch200/yotams2/venvs/sac/bin/python -u ~/SAC-SAR-SSL/scripts/pinnanet/smoke.py
