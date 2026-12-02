#!/bin/bash
#SBATCH --job-name=atlas_emb
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,282,283,284,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --nice=100
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Cue atlas §3 novelty (Yotam 12-02 23:20): pooled ipd16_nosac + C2 embeddings of the 4,000 pretrain4k clips. Short GPU job, nice 100.
set -euo pipefail
source ~/sac-ssamba/env.sh
echo "$(date) $(hostname) job $SLURM_JOB_ID $(nvidia-smi --query-gpu=name --format=csv,noheader)"
"$PYTHON" -u ~/SAC-SAR-SSL/scripts/cue_atlas/embeddings.py
echo "$(date) done"
