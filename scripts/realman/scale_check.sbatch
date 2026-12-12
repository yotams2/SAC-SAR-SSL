#!/bin/bash
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,282,283,284,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Divergence diagnostic (12-12): forward-only matched-epoch scale check (code/scale_check.py). Diagnostic only.
set -uo pipefail
source "$HOME/sac-ssamba/env.sh"; export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src
cd "$HOME/SAC-SAR-SSL/code"; echo "$(date) $(hostname) git $(git rev-parse --short HEAD 2>/dev/null)"
"$PYTHON" -u scale_check.py /scratch200/yotams2/SAC-SAR-SSL/exp/_diag_div/scale_check.json
echo "$(date) done"
