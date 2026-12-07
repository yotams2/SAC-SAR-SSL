#!/bin/bash
#SBATCH --job-name=segsac_launchBseg
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --exclude=compute-0-392
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=0:15:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# segSAC 2B (Yotam 12-07 12:08: B under A's rules): launch specobj_segsc2_r1 once its dry run (afterok) PASSED.
# launch_B.sh refuses if dryB_seg.json is not PASS or /scratch200 has < 60 GB free (then: ask Yotam).
set -euo pipefail
cd ~/SAC-SAR-SSL
echo "$(date) $(hostname) job $SLURM_JOB_ID"
bash scripts/segsac/launch_B.sh seg
