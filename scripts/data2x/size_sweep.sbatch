#!/bin/bash
#SBATCH --job-name=size_sweep
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=3:00:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# 2x source size sweep (Yotam 12-02 23:09): nested sub-subsets of the staged LibriSpeech tar vs the 1x coverage stats.
set -euo pipefail
source ~/sac-ssamba/env.sh
D=/scratch200/yotams2/SAC-SAR-SSL/data
L=${TMPDIR:-/tmp}/sw_$SLURM_JOB_ID; mkdir -p $L; trap 'rm -rf $L' EXIT
tar -xf $D/SrcSig_librispeech_tc100_sub.tar -C $L
"$PYTHON" -u ~/SAC-SAR-SSL/scripts/data2x/size_sweep.py $L/tc100 $D/librispeech_tc100_sub.tsv $D/librispeech_tc100_2x
