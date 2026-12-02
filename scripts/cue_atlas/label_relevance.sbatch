#!/bin/bash
#SBATCH --job-name=atlas_rel
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=2:00:00
#SBATCH --nice=100
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Cue atlas §2 label relevance (diagnostic only). argv: spatial | speech | mono | all
/scratch200/yotams2/venvs/sac/bin/python -u ~/SAC-SAR-SSL/scripts/cue_atlas/label_relevance.py "$@"
