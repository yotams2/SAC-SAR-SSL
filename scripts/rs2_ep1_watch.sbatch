#!/bin/bash
#SBATCH --job-name=rs2_ep1_watch
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=20:00:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Reverse stage 2 (b), 2026-12-01: once <exp>/encoder_epoch1.pth (first snapshot after the 300-step head-only warm-up)
# exists, submit its frozen spatial evals (TDOA T60 DRR C50 ABS, lineareval R8, nice 100) as <label>_ep1, then exit.
# Usage, from the SAC-SAR-SSL root: sbatch scripts/rs2_ep1_watch.sbatch <exp dir> <label>
set -uo pipefail
EXP=$1 L=$2
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
until [ -f "$EXP/encoder_epoch1.pth" ] || [ -f "$EXP/.done" ]; do sleep 300; done
[ -f "$EXP/encoder_epoch1.pth" ] || { echo "no epoch-1 snapshot"; exit 1; }
sleep 60  # save_atomic writes via rename, but leave a margin
CLEAN_FROZEN_CKPT=1 EVAL_TASKS="TDOA T60 DRR C50 ABS" EXTRA_ARGS="--ssamba-input ipd" sbatch --parsable --nice=100 \
	--job-name=${L}_ep1 scripts/ssamba_spatial_snapshot_eval.sbatch "$EXP/encoder_epoch1.pth" "${L}_ep1" lineareval
