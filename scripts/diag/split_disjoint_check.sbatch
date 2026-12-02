#!/bin/bash
#SBATCH --job-name=split_disjoint
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Yotam 2026-12-02 20:25, data-scaling §1: pretraining set vs every probe set, shared rooms / positions / seeds / speakers. CPU only.
set -euo pipefail
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} git $(git -C "$SLURM_SUBMIT_DIR" rev-parse --short HEAD)"
/scratch200/yotams2/venvs/sac/bin/python -u "$SLURM_SUBMIT_DIR/scripts/diag/split_disjoint_check.py"
echo "$(date) done"
