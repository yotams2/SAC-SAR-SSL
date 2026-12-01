#!/bin/bash
#SBATCH --job-name=hubert_labels
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# HuBERT iteration-1 k-means labels (RQ3 arm C2, 2026-12-01): code/hubert_kmeans_labels.py on unpaired-4s v1.
# Output: /scratch200/yotams2/SAC-SAR-SSL/exp/hubert_labels/ (kmeans.pkl, kmeans_labels_{pretrain,preval}.npy, info.json)
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$HOME/sac-ssamba/env.sh"
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local}"
echo "git $(git -C "$REPO_ROOT" rev-parse --short HEAD)$(git -C "$REPO_ROOT" diff --quiet || echo -dirty)"
cd "$REPO_ROOT/code"
"$PYTHON" -u hubert_kmeans_labels.py --tar /scratch200/yotams2/SAC-SAR-SSL/data/MicSig/simu_pretrain.tar \
	--out-dir /scratch200/yotams2/SAC-SAR-SSL/exp/hubert_labels --num-workers 6
echo "$(date) done"
