#!/bin/bash
#SBATCH --job-name=sarssl_headroom
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --exclude=compute-0-392
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --nice=100
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Headroom across bases (Yotam 12-07 ~23:10; decisions 23:15): CPU only, eval only, no download.
# Step 1 pooled spatial-encoder embeddings of the Interspeech SAR-SSL checkpoints (CCSR-only, CCSR + SAC) on the atlas
# spatial train subset; step 2 dR2 of SAC-5 beyond them (gramt_incremental.py method). SARSSL_SMOKE_N>0: embeddings of N clips only.
set -euo pipefail
source ~/sac-ssamba/env.sh
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
P=/scratch200/yotams2/venvs/sac/bin/python; S=~/SAC-SAR-SSL/scripts/cue_atlas
PRE=/scratch200/yotams2/SAC-SAR-SSL/exp/pretrain; OUT=/scratch200/yotams2/SAC-SAR-SSL/exp/cue_atlas
echo "$(date) $(hostname) job $SLURM_JOB_ID smoke ${SARSSL_SMOKE_N:-0}"
if [ "${SARSSL_SMOKE_N:-0}" -gt 0 ]; then
  $P -u $S/sarssl_pemb.py sarssl_ccsr $PRE/sarssl_02041034_r1129
  $P -u $S/sarssl_pemb.py sarssl_ccsrsac $PRE/sarssl_02010901_r1129
  echo "$(date) smoke done"; exit 0
fi
[ -f $OUT/pemb_sarssl_ccsr_spatial_train.npy ] || $P -u $S/sarssl_pemb.py sarssl_ccsr $PRE/sarssl_02041034_r1129
[ -f $OUT/pemb_sarssl_ccsrsac_spatial_train.npy ] || $P -u $S/sarssl_pemb.py sarssl_ccsrsac $PRE/sarssl_02010901_r1129
$P -u $S/sarssl_incremental.py
echo "$(date) done"
