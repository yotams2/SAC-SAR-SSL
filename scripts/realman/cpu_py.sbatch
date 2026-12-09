#!/bin/bash
#SBATCH --job-name=rm_cpu
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --constraint=ib_dj
#SBATCH --exclude=compute-0-284
#SBATCH --cpus-per-task=2
#SBATCH --mem=40G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# RealMAN pilot: run one python script of scripts/realman on CPU (nice 100). usage: sbatch cpu_py.sbatch SCRIPT.py ARGS...
set -euo pipefail
source "$HOME/sac-ssamba/env.sh"
echo "$(date) $(hostname) job $SLURM_JOB_ID: $*"
nice -n 19 "$PYTHON" -u "$HOME/SAC-SAR-SSL/scripts/realman/$@"
echo "$(date) done"
