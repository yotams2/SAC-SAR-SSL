#!/bin/bash
#SBATCH --job-name=segsac_ctrl
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --exclude=compute-0-392
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=8:00:00
#SBATCH --nice=100
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# segSAC Phase 0 headroom controls (Yotam 12-07 12:55; decisions a351176). CPU. args: script.py base (tokens.py gramt | controls.py c2|gramt)
set -euo pipefail
source ~/sac-ssamba/env.sh
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
echo "$(date) $(hostname) job $SLURM_JOB_ID args $*"
cd ~/SAC-SAR-SSL/scripts/segsac
"$PYTHON" -u phase0.py test
"$PYTHON" -u "$@"
echo "$(date) done"
