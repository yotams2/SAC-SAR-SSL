#!/bin/bash
#SBATCH --job-name=wavlm_pool
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Reverse stage 2 (a), 2026-12-01: WavLM Base+ pooled L5 / L10 / L13 + SAC cues of every pretraining clip, residual fit
# (code/wavlm_pool.py). Output: /scratch200/yotams2/SAC-SAR-SSL/exp/wavlm_targets/
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$HOME/sac-ssamba/env.sh"
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src HF_HUB_OFFLINE=1
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
cd "$REPO_ROOT/code"
"$PYTHON" -u wavlm_pool.py --tar /scratch200/yotams2/SAC-SAR-SSL/data/MicSig/simu_pretrain.tar \
	--out-dir /scratch200/yotams2/SAC-SAR-SSL/exp/wavlm_targets
echo "$(date) done"
