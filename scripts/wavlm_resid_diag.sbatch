#!/bin/bash
#SBATCH --job-name=wavlm_resid_diag
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,282,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Reverse stage 2 (a) residual sanity diagnostic (2026-12-02): code/wavlm_resid_diag.py; also writes wavlm_resid_zero.npz.
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$HOME/sac-ssamba/env.sh"
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src HF_HUB_OFFLINE=1
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
cd "$REPO_ROOT/code"
"$PYTHON" -u wavlm_resid_diag.py
echo "$(date) done"
