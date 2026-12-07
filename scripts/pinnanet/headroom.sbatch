#!/bin/bash
#SBATCH --job-name=pinna_headroom
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --nice=100
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# PinnaNet headroom test part (2) (Yotam 12-07 16:25, pre-registered 16:40): CPU, eval only, HF cache offline.
# Step 1 PinnaNet embeddings of the atlas spatial train subset (gramt_pemb.py, GRAM-T readout); step 2 dR2 of SAC-5 beyond
# them, EXACTLY gramt_incremental.py (+ PCA-256), reading = verdict_1207 (TDOA, full-dim primary).
set -euo pipefail
source ~/sac-ssamba/env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
P=/scratch200/yotams2/venvs/sac/bin/python; S=~/SAC-SAR-SSL/scripts/cue_atlas
echo "$(date) $(hostname) job $SLURM_JOB_ID"
[ -f /scratch200/yotams2/SAC-SAR-SSL/exp/cue_atlas/pemb_pinnanet_spatial_train.npy ] || PEMB_MODEL=labhamlet/PinnaNet PEMB_TAG=pinnanet $P -u $S/gramt_pemb.py
INC_TAG=pinnanet $P -u $S/gramt_incremental.py
echo "$(date) done"
