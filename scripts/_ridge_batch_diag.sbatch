#!/bin/bash
#SBATCH --job-name=ridge_batch_diag
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,282,283,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
set -euo pipefail
source "$HOME/sac-ssamba/env.sh"; export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src
P=/scratch200/yotams2/SAC-SAR-SSL/exp/ssamba_pretrain
cd "${SLURM_SUBMIT_DIR}/code"
"$PYTHON" -u _ridge_batch_diag.py ipd16_sac=$P/ipd16_sac/encoder_final.pth rs2seg_step420=/scratch200/yotams2/SAC-SAR-SSL/exp/_rs2seg_step420/encoder_final.pth random_ipd16=random:$P/ipd16_sac/encoder_final.pth
