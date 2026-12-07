#!/bin/bash
#SBATCH --job-name=segsac_sc2tar
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --exclude=compute-0-392
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=10:00:00
#SBATCH --nice=100
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# segSAC Phase 2B (Yotam 12-07 11:15 / 12:08): UNLABELLED SC2 audio in the trainer's tar format (members pretrain/<i>.wav =
# the 84,843 rendered SC2 TRAIN clips, preval/<i>.wav = the 9,981 VALIDATION clips; no label files). The probe test split
# (pretest) is NOT included. Builds the offset index (<tar>.index.json) and checks counts.
set -euo pipefail
source ~/sac-ssamba/env.sh
source ~/SAC-SAR-SSL/scripts/space_guard.sh; space_guard
SRC=/scratch200/yotams2/sac-ssamba/data/SpeechCommands/simu
DST=/scratch200/yotams2/SAC-SAR-SSL/data/MicSig/sc2_simu_pretrain.tar
echo "$(date) $(hostname) job $SLURM_JOB_ID"
[ ! -e "$DST" ] || { echo "$DST exists: refusing"; exit 1; }
tar -cf "$DST.part" -C "$SRC" pretrain preval
mv "$DST.part" "$DST"; ls -la "$DST"
"$PYTHON" - "$DST" <<'PY'
import sys, os
sys.path.insert(0, os.path.expanduser('~/SAC-SAR-SSL/code'))
from ssamba_spatial_pretrain import tar_index
idx = tar_index(sys.argv[1])
n = {s: sum(k.startswith(s + '/') for k in idx) for s in ('pretrain', 'preval', 'pretest')}
print(n); assert n == {'pretrain': 84843, 'preval': 9981, 'pretest': 0}, n
PY
echo "$(date) done"; quota -s -f /scratch200 || true
