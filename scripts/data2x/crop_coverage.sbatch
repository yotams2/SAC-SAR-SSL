#!/bin/bash
#SBATCH --job-name=crop_cov
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --constraint=ib_dj
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=3:00:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# 2x data (12-02): expected unique hours / crops-per-source of 50,000 1x-style crops: WSJ0 tr vs LibriSpeech subsets.
set -euo pipefail
source ~/sac-ssamba/env.sh
L=${TMPDIR:-/tmp}/cc_$SLURM_JOB_ID; mkdir -p $L; trap 'rm -rf $L' EXIT
tar -xf /scratch200/yotams2/SAC-SAR-SSL/data/SrcSig_librispeech_tc100_sub.tar -C $L
"$PYTHON" -u ~/SAC-SAR-SSL/scripts/data2x/crop_coverage.py /moshe-data/blaufer-data/yotams2/SAC-SAR-SSL/data/SrcSig/wsj0/tr \
  /scratch200/yotams2/SAC-SAR-SSL/data/librispeech_tc100_sub.tsv $L/tc100 50000
