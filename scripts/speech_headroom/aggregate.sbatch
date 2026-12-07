#!/bin/bash
#SBATCH --job-name=sh_aggregate
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=0:20:00
#SBATCH --nice=100
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
set -euo pipefail
/scratch200/yotams2/venvs/sac/bin/python -u ~/SAC-SAR-SSL/scripts/speech_headroom/aggregate.py
