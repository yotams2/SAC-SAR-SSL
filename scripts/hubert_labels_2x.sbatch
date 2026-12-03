#!/bin/bash
#SBATCH --job-name=hubert_labels_2x
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=16:00:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Spectral 2x (Yotam 12-03 12:45): HuBERT it1 k-means labels with EXACTLY the 1x procedure (same code, fit_frac 0.1, seed 1)
# on 1x + the LibriSpeech 2x half (multi-tar). Output: exp/hubert_labels_2x/
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$HOME/sac-ssamba/env.sh"
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local}"
echo "git $(git -C "$REPO_ROOT" rev-parse --short HEAD)$(git -C "$REPO_ROOT" diff --quiet || echo -dirty)"
cd "$REPO_ROOT/code"
"$PYTHON" -u hubert_kmeans_labels.py --tar /scratch200/yotams2/SAC-SAR-SSL/data/MicSig/simu_pretrain.tar \
	--extra-tar /scratch200/yotams2/SAC-SAR-SSL/data/MicSig/simu_ls2x_pretrain.tar \
	--out-dir /scratch200/yotams2/SAC-SAR-SSL/exp/hubert_labels_2x --num-workers 6
echo "$(date) done"
