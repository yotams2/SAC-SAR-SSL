#!/bin/bash
#SBATCH --job-name=d3_decoder_use
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=1:30:00
#SBATCH --nice=100
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Phase 0 D3 (Yotam 11-28, eval only): decoder use of the spatial tokens (code/d3_decoder_use.py). Args as swap_shufdiag.sbatch.
set -euo pipefail
source ~/sac-ssamba/env.sh
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
cd "${SLURM_SUBMIT_DIR:-$(pwd)}/code"
$PYTHON -u d3_decoder_use.py "$@"
echo "$(date) done"
