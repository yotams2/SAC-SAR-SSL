#!/bin/bash
#SBATCH --job-name=atlas_smoke
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=0:30:00
#SBATCH --nice=100
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
/scratch200/yotams2/venvs/sac/bin/python -u ~/SAC-SAR-SSL/scripts/cue_atlas/smoke.py
