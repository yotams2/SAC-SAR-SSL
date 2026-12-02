#!/bin/bash
#SBATCH --job-name=dump_egemaps
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,282,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# C4 cues (2026-12-02): code/dump_egemaps.py -> exp/eg18_cues/ (eGeMAPS-18 of the mid channel, mono SAC eg18 normalisation).
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$HOME/sac-ssamba/env.sh"
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src
X=/scratch200/yotams2/SAC-SAR-SSL
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
cd "$REPO_ROOT/code"
"$PYTHON" -u dump_egemaps.py --tar $X/data/MicSig/simu_pretrain.tar --out-dir $X/exp/eg18_cues
echo "$(date) done"
