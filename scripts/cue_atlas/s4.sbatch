#!/bin/bash
#SBATCH --job-name=atlas_s4
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=8:00:00
#SBATCH --nice=100
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Cue atlas chain to §4 (Yotam 12-03 00:11): §2 relevance with the training cues + subsets -> §3 label-free -> §4 verdict.
# Runs after atlas_tcues (training cues) and atlas_emb (pooled embeddings) via --dependency=afterok.
set -euo pipefail
source ~/sac-ssamba/env.sh
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
P=/scratch200/yotams2/venvs/sac/bin/python; S=~/SAC-SAR-SSL/scripts/cue_atlas
echo "$(date) $(hostname) job $SLURM_JOB_ID"
$P -u $S/label_free.py
echo "$(date) label-free done"
$P -u $S/label_relevance.py all
echo "$(date) relevance done"
$P -u $S/verdict.py
echo "$(date) done"
