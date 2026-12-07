#!/bin/bash
#SBATCH --job-name=segsac_launchBseg3
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --constraint=ib_dj
#SBATCH --exclude=compute-0-351,compute-0-392
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --time=3:00:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Replaces launch_B_seg2.sbatch (23957248; which replaced 23957095). segSAC 2B (B under A's rules): launch specobj_segsc2_r1 once its dry run
# (afterok) PASSED. Yotam 12-07 15:55 pre-authorised: if the 60 GB guard would block it, run archive_free.sh
# (v1_teacher_amba_s1.npy + simu_paired_dry.tar -> /moshe-data), then retry. Yotam 12-07 15:55, THIS launch only: after the
# archive, launch if >= 50 GB free (MIN_FREE_GB=50 for launch_B.sh's guard); < 50 GB: STOP, ask Yotam. Guard stays 60 elsewhere.
set -euo pipefail
cd ~/SAC-SAR-SSL; source scripts/space_guard.sh
echo "$(date) $(hostname) job $SLURM_JOB_ID"
free=$(space_free_gb) || { echo "STOP: quota unreadable on $(hostname): not archiving; ASK YOTAM"; exit 3; }
echo "free ${free} GB"
if [ "$free" -lt 60 ]; then
	echo "$(date) guard would block: running the pre-authorised archive"
	bash scripts/segsac/archive_free.sh
	export MIN_FREE_GB=50   # segsc2 launch only (Yotam 15:55)
	space_guard || { echo "STOP: still < 50 GB after the pre-authorised archive: ASK YOTAM (segsc2 NOT launched)";
		touch /scratch200/yotams2/SAC-SAR-SSL/exp/segsac/ASK_YOTAM_disk; exit 2; }
fi
bash scripts/segsac/launch_B.sh seg
