#!/bin/bash
#SBATCH --job-name=wavlm_seg_pool
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# rs2seg (Yotam 2026-12-02 12:45): WavLM L13 pooled over the encoder's 16 time columns (256 ms), time-aligned
# (code/wavlm_seg_pool.py). Output: /scratch200/yotams2/SAC-SAR-SSL/exp/wavlm_targets/wavlm_seg_{pretrain,preval}_L13.npy
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$HOME/sac-ssamba/env.sh"
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src HF_HUB_OFFLINE=1
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
cd "$REPO_ROOT/code"
"$PYTHON" -u wavlm_seg_pool.py --tar /scratch200/yotams2/SAC-SAR-SSL/data/MicSig/simu_pretrain.tar \
	--out-dir /scratch200/yotams2/SAC-SAR-SSL/exp/wavlm_targets
echo "$(date) done"
