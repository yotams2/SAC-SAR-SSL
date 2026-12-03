#!/bin/bash
#SBATCH --job-name=atlas_incr
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --nice=100
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Incremental-relevance check (Yotam 12-03 08:43): dR2 of SAC-5 beyond ipd16_nosac, d acc of eGeMAPS-18 beyond C2.
# Runs after atlas_pemb (afterok).
set -euo pipefail
source ~/sac-ssamba/env.sh
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
P=/scratch200/yotams2/venvs/sac/bin/python; S=~/SAC-SAR-SSL/scripts/cue_atlas
echo "$(date) $(hostname) job $SLURM_JOB_ID"
$P -u $S/incremental.py
echo "$(date) done"
