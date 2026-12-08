#!/bin/bash
#SBATCH --job-name=mrs_wait_token
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --cpus-per-task=1
#SBATCH --mem=200M
#SBATCH --time=24:00:00
#SBATCH --nice=100
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# MRSSpeech Step 0 (decisions 12-08 23:17): wait until the HF token file exists ($HF_HOME/token, written by Yotam),
# then space_guard 60 and submit the staging array (4 tasks) + the label check (afterok). Never reads or prints the token.
set -euo pipefail
source ~/sac-ssamba/env.sh
T=${HF_TOKEN_FILE:-$HF_HOME/token}
until [ -s "$T" ]; do sleep 60; done
echo "$(date) token file present; perms $(stat -c %a "$T")"
source ~/SAC-SAR-SSL/scripts/space_guard.sh; space_guard 60
A=$(sbatch --parsable --array=0-3 ~/SAC-SAR-SSL/scripts/mrs/stage.sbatch)
B=$(sbatch --parsable --dependency=afterok:$A ~/SAC-SAR-SSL/scripts/mrs/label_check.sbatch)
echo "$(date) submitted staging array $A, label check $B"
