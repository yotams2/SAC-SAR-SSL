#!/bin/bash
#SBATCH --job-name=sac_cue_table
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,282,283,284,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# B1 + B2 groundwork (2026-12-02 21:25): per-clip SAC cue table of the 1x pretrain split + target sharpness.
set -euo pipefail
source $HOME/sac-ssamba/env.sh
cd $HOME/SAC-SAR-SSL/code
"$PYTHON" -u ../scripts/diag/sac_cue_table.py "$@"
