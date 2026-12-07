#!/bin/bash
#SBATCH --job-name=sh_gramt_pemb
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=8:00:00
#SBATCH --nice=100
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Speech headroom (Yotam 12-07 09:35): GRAM-T embeddings of the atlas speech-probe draws. CPU, eval only, HF cache offline.
set -euo pipefail
source ~/sac-ssamba/env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
echo "$(date) $(hostname) job $SLURM_JOB_ID smoke=${GRAMT_SMOKE_N:-0}"
/scratch200/yotams2/venvs/sac/bin/python -u ~/SAC-SAR-SSL/scripts/speech_headroom/gramt_speech_pemb.py
echo "$(date) done"
