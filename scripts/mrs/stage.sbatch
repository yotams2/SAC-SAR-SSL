#!/bin/bash
#SBATCH --job-name=mrs_stage
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --constraint=ib_dj
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=8:00:00
#SBATCH --nice=100
#SBATCH --output=/scratch200/yotams2/logs/%x_%A_%a.out
# MRSSpeech Step 0a (Yotam 12-08 23:15; decisions 23:17): stage STATIC >= 4 s segments, per session, node-local raw,
# 16 kHz int16 stereo tars to /scratch200/yotams2/mrs_speech/shards. Array task i takes sessions_chunk_<i>.txt.
# Env: SESS_LIST (override, e.g. the smoke list), ALLOW_ANON=1 only for a smoke run. Token: $HF_HOME/token (never echoed).
set -euo pipefail
source ~/sac-ssamba/env.sh
O=/scratch200/yotams2/mrs_speech
S=${SESS_LIST:-$O/chunks/sessions_chunk_${SLURM_ARRAY_TASK_ID:-0}.txt}
L=${TMPDIR:-/tmp}/mrs_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}; mkdir -p $L; trap 'rm -rf $L' EXIT
echo "$(date) $(hostname) job ${SLURM_JOB_ID} task ${SLURM_ARRAY_TASK_ID:-} list $S ($(wc -l < $S) sessions)"; df -h $L | tail -1
"$PYTHON" -u ~/SAC-SAR-SSL/scripts/mrs/stage_sessions.py $O/segments.tsv $S $O $L
echo "$(date) done"; quota -s -f /scratch200 | tail -1 || true
