#!/bin/bash
#SBATCH --job-name=segsac_p0
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --exclude=compute-0-392
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=8:00:00
#SBATCH --nice=100
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# SC2 segSAC Phase 0 (Yotam 12-07 11:15; decisions c248295). CPU. args: mode (dtw | wsj0 | lr | emb gramt)
set -euo pipefail
source ~/sac-ssamba/env.sh
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
echo "$(date) $(hostname) job $SLURM_JOB_ID args $* smoke=${SMOKE:-0}"
cd ~/SAC-SAR-SSL/scripts/segsac
if [ "$1" = emb ]; then "$PYTHON" -u emb_queries.py "$2"; else "$PYTHON" -u phase0.py "$1"; fi
echo "$(date) done"
