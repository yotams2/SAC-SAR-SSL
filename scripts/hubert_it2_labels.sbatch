#!/bin/bash
#SBATCH --job-name=hubert_it2_labels
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,282,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# HuBERT iteration-2 labels (RQ3 C2-it2, 2026-12-02): code/hubert_it2_labels.py, C2 s1 layer 12, k 500.
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$HOME/sac-ssamba/env.sh"
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src
X=/scratch200/yotams2/SAC-SAR-SSL
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "git $(git -C "$REPO_ROOT" rev-parse --short HEAD)$(git -C "$REPO_ROOT" diff --quiet || echo -dirty)"
cd "$REPO_ROOT/code"
"$PYTHON" -u hubert_it2_labels.py --tar $X/data/MicSig/simu_pretrain.tar --ckpt $X/exp/joint_pretrain/specobj_c2/spec_encoder_final.pth \
	--out-dir $X/exp/hubert_it2_labels --layer 12 --k 500
echo "$(date) done"
