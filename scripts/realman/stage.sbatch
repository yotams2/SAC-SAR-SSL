#!/bin/bash
#SBATCH --job-name=rm_stage
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --constraint=ib_dj
#SBATCH --exclude=compute-0-[284,348]
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=10:00:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%A_%a.out
# RealMAN pilot Step 0a/0b (decisions 12-09 08:08): array task i = line i+1 of lists/archives.tsv (split kind scene path size).
# Anonymous downloads (no token). Raw archive + FLACs node-local only, deleted after; outputs in /scratch200/yotams2/realman.
set -euo pipefail
source ~/sac-ssamba/env.sh
O=/scratch200/yotams2/realman
read -r SPLIT KIND SCENE RP SZ < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $O/lists/archives.tsv)
L=${TMPDIR:-/tmp}/rmst_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}; mkdir -p $L; trap 'rm -rf $L' EXIT
echo "$(date) $(hostname) task $SLURM_ARRAY_TASK_ID: $SPLIT $KIND $SCENE $RP ($SZ B)"; df -h $L | tail -1
"$PYTHON" -u ~/SAC-SAR-SSL/scripts/realman/stage_scene.py $SPLIT $KIND $SCENE $RP $O $L /scratch200/yotams2/realman_feas/info
echo "$(date) done"
