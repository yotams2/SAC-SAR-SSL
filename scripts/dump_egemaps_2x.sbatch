#!/bin/bash
#SBATCH --job-name=dump_egemaps_2x
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,282,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Spectral 2x (Yotam 12-03 12:45): C4 eGeMAPS-18 cues + normalisation stats with EXACTLY the 1x procedure on 1x + the 2x half. -> exp/eg18_cues_2x/
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$HOME/sac-ssamba/env.sh"
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src
X=/scratch200/yotams2/SAC-SAR-SSL
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
cd "$REPO_ROOT/code"
"$PYTHON" -u dump_egemaps.py --tar $X/data/MicSig/simu_pretrain.tar --extra-tar $X/data/MicSig/simu_ls2x_pretrain.tar --out-dir $X/exp/eg18_cues_2x
echo "$(date) done"
