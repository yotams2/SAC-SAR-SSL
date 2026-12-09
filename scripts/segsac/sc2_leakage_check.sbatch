#!/bin/bash
#SBATCH --job-name=sc2_leak
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --constraint=ib_dj
#SBATCH --exclude=compute-0-351,compute-0-392
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# SC2 in-domain branch leakage check (Yotam 12-09): official SC2 lists from the moshe archive vs the pretraining tar + probe draws. CPU, read-only.
set -euo pipefail
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} git $(git -C "$SLURM_SUBMIT_DIR" rev-parse --short HEAD)"
ls -la /moshe-data/blaufer-data/yotams2/data/speech_commands_v0.02.tar.gz
/scratch200/yotams2/venvs/sac/bin/python -u "$SLURM_SUBMIT_DIR/scripts/segsac/sc2_leakage_check.py"
echo "$(date) done"
