#!/bin/bash
#SBATCH --job-name=segsac_p0emb
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,282,283,284,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --nice=100
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# SC2 segSAC Phase 0 (Yotam 12-07 11:15; decisions c248295). GPU eval-only (C2 query embeddings), nice 100. args: emb c2
set -euo pipefail
source ~/sac-ssamba/env.sh
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
echo "$(date) $(hostname) job $SLURM_JOB_ID args $* smoke=${SMOKE:-0}"
cd ~/SAC-SAR-SSL/scripts/segsac
if [ "$1" = emb ]; then "$PYTHON" -u emb_queries.py "$2"; else "$PYTHON" -u phase0.py "$1"; fi
echo "$(date) done"
