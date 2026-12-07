#!/bin/bash
#SBATCH --job-name=segsac_eg18_sc2
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,282,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --open-mode=append
#SBATCH --nice=100
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# segSAC Phase 2B (Yotam 12-07): C4 eGeMAPS-18 cues + stats with the 1x procedure on the UNLABELLED SC2 train audio (2-s clips as they are). -> exp/eg18_cues_sc2/
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$HOME/sac-ssamba/env.sh"
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src
X=/scratch200/yotams2/SAC-SAR-SSL
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
cd "$REPO_ROOT/code"
"$PYTHON" -u dump_egemaps.py --tar /scratch200/yotams2/SAC-SAR-SSL/data/MicSig/sc2_simu_pretrain.tar --num-train 84843 --out-dir $X/exp/eg18_cues_sc2
echo "$(date) done"
