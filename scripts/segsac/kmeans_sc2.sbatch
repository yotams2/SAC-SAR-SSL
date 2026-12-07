#!/bin/bash
#SBATCH --job-name=segsac_kmeans_sc2
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=16:00:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# segSAC Phase 2B (Yotam 12-07): HuBERT it1 k-means (k 100) with C2's procedure (same code, fit_frac 0.1, seed 1) on the
# UNLABELLED SC2 train audio (84,843 2-s clips; --short-ok: real frames only, padding -1). Output: exp/hubert_labels_sc2/
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$HOME/sac-ssamba/env.sh"
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local}"
echo "git $(git -C "$REPO_ROOT" rev-parse --short HEAD)$(git -C "$REPO_ROOT" diff --quiet || echo -dirty)"
cd "$REPO_ROOT/code"
"$PYTHON" -u hubert_kmeans_labels.py --tar /scratch200/yotams2/SAC-SAR-SSL/data/MicSig/sc2_simu_pretrain.tar --num-train 84843 --short-ok \
	--out-dir /scratch200/yotams2/SAC-SAR-SSL/exp/hubert_labels_sc2 --num-workers 6
echo "$(date) done"
