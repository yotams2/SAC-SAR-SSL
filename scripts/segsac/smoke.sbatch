#!/bin/bash
#SBATCH --job-name=segsac_p0smoke
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --exclude=compute-0-392
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=0:40:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
set -euo pipefail
source ~/sac-ssamba/env.sh
export OMP_NUM_THREADS=16 SMOKE=1
cd ~/SAC-SAR-SSL/scripts/segsac
for m in test dtw wsj0; do "$PYTHON" -u phase0.py $m; done
echo "$(date) SMOKE DONE"
