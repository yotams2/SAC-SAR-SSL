#!/bin/bash
#SBATCH --job-name=gramt_headroom
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --nice=100
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# GRAM-T headroom check (Yotam 12-05 17:15): CPU only, eval only, no download (HF cache, offline).
# Step 1 GRAM-T embeddings of the atlas spatial train subset; step 2 dR2 of SAC-5 beyond them (incremental.py method).
set -euo pipefail
source ~/sac-ssamba/env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
P=/scratch200/yotams2/venvs/sac/bin/python; S=~/SAC-SAR-SSL/scripts/cue_atlas
echo "$(date) $(hostname) job $SLURM_JOB_ID"
[ -f /scratch200/yotams2/SAC-SAR-SSL/exp/cue_atlas/pemb_gramt_spatial_train.npy ] || $P -u $S/gramt_pemb.py
$P -u $S/gramt_incremental.py
echo "$(date) done"
