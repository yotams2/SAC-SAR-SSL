#!/bin/bash
#SBATCH --job-name=rm_drr
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --constraint=ib_dj
#SBATCH --exclude=compute-0-[284,348,356]
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%A_%a.out
# RealMAN DRR labels (Yotam go 12-12; report-only). Array task i = line i+1 of /scratch200/yotams2/realman/lists/drr.tsv (split scene).
# Downloads + extraction node-local only (deleted); writes only small jsonl to /scratch200. Refuses to start below the 60 GB guard.
set -euo pipefail
source ~/sac-ssamba/env.sh; source ~/SAC-SAR-SSL/scripts/space_guard.sh
space_guard 60 || exit 1
read -r SPLIT SCENE < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" /scratch200/yotams2/realman/lists/drr.tsv)
L=${TMPDIR:-/tmp}/rmdrr_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}; mkdir -p $L; trap 'rm -rf $L' EXIT
case "$(realpath $L)" in /scratch200*) echo "local dir on /scratch200: refuse"; exit 1;; esac
echo "$(date) $(hostname) task $SLURM_ARRAY_TASK_ID: $SPLIT $SCENE"; df -h $L | tail -1
cd ~/SAC-SAR-SSL/scripts/realman
nice -n 19 "$PYTHON" -u stage_drr.py $SPLIT $SCENE /scratch200/yotams2/realman/drr $L /scratch200/yotams2/SAC-SAR-SSL/data/MicSig/realman_probe.tar.meta.jsonl
echo "$(date) done"
