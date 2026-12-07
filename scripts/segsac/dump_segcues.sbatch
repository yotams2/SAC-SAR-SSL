#!/bin/bash
#SBATCH --job-name=segsac_dump
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --exclude=compute-0-392
#SBATCH --cpus-per-task=12
#SBATCH --mem=24G
#SBATCH --time=4:00:00
#SBATCH --nice=100
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# segSAC (Yotam 12-07 11:15; decisions c248295): per-clip MFCC13 + frame energies for --seg-cues-dir. args: TAR OUT [NUM_TRAIN]
set -euo pipefail
source ~/sac-ssamba/env.sh
echo "$(date) $(hostname) job $SLURM_JOB_ID args $*"
"$PYTHON" -u ~/SAC-SAR-SSL/code/dump_segcues.py --tar "$1" --out-dir "$2" --num-train "${3:-50000}" --num-workers 10
echo "$(date) done"
