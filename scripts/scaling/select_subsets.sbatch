#!/bin/bash
#SBATCH --job-name=scale_select
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --exclude=compute-0-392
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Data-scaling curve (Yotam 12-08 23:25; decisions b005523): draw the nested stratified 1/4 and 1/2 subsets of the 1x clips. CPU only.
set -euo pipefail
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} git $(git -C "$SLURM_SUBMIT_DIR" rev-parse --short HEAD)"
/scratch200/yotams2/venvs/sac/bin/python -u "$SLURM_SUBMIT_DIR/scripts/scaling/select_subsets.py" /scratch200/yotams2/SAC-SAR-SSL/data/MicSig/subsets_1x
echo "$(date) done"
