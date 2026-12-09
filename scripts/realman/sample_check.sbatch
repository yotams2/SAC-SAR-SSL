#!/bin/bash
#SBATCH --job-name=realman_sample
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --constraint=ib_dj
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=2:00:00
#SBATCH --nice=100
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# RealMAN feasibility (Yotam 12-09 07:40, decisions 07:41): FEASIBILITY ONLY, no GPU, < 2 GB. One scene archive
# (train/ma_speech/LivingRoom2.rar, 0.95 GB, anonymous single-file download) to node-local disk; list it with the
# cluster's bsdtar (libarchive 3.8.1); extract static-clip channels 0, 9-16 only; format + geometry / azimuth-convention
# check; node-local files deleted on exit. Keeps only the listing + result json in /scratch200/yotams2/realman_feas.
set -euo pipefail
source ~/sac-ssamba/env.sh
BSDTAR=/powerapps/share/rocky9/mamba/miniforge3/bin/bsdtar
O=/scratch200/yotams2/realman_feas
L=${TMPDIR:-/tmp}/rm_${SLURM_JOB_ID}; mkdir -p $L/x; trap 'rm -rf $L' EXIT
echo "$(date) $(hostname)"; df -h $L | tail -1
curl -sfL -m 1800 https://huggingface.co/datasets/AISHELL/RealMAN/resolve/main/train/ma_speech/LivingRoom2.rar -o $L/s.rar \
  -w 'download: %{size_download} B in %{time_total} s = %{speed_download} B/s\n'
$BSDTAR -tvf $L/s.rar > $O/LivingRoom2_listing.txt; wc -l < $O/LivingRoom2_listing.txt; head -5 $O/LivingRoom2_listing.txt
awk '{print $NF}' $O/LivingRoom2_listing.txt | grep -E '/static/.*_CH(0|9|1[0-6])\.flac$' > $L/want.txt || true; wc -l < $L/want.txt
$BSDTAR -xf $L/s.rar -C $L/x -T $L/want.txt
rm $L/s.rar; du -sh $L/x; find $L/x -name '*.flac' | wc -l
"$PYTHON" -u ~/SAC-SAR-SSL/scripts/realman/sample_check.py $L/x $O/info/train_train_static_source_location.csv $O/sample_check.json
echo "$(date) done"
