#!/bin/bash
#SBATCH --job-name=mrs_labelcheck
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --constraint=ib_dj
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=4:00:00
#SBATCH --nice=100
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# MRSSpeech Step 0b label check = GATE (decisions 12-08 23:17). Args via env: N_STATIC (600), N_DYN (150), OUT_TAG.
set -euo pipefail
source ~/sac-ssamba/env.sh
O=/scratch200/yotams2/mrs_speech
OUT=$O/label_check${OUT_TAG:-}
L=${TMPDIR:-/tmp}/mrslc_${SLURM_JOB_ID}; mkdir -p $L; trap 'rm -rf $L' EXIT
echo "$(date) $(hostname) job ${SLURM_JOB_ID}: $(ls $O/shards/*.tar | wc -l) shards"
"$PYTHON" -u ~/SAC-SAR-SSL/scripts/mrs/label_check.py $O/shards /scratch200/yotams2/mrsaudio_feas/meta $OUT $L ${N_STATIC:-600} ${N_DYN:-150}
echo "$(date) done"
