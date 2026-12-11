#!/bin/bash
#SBATCH --job-name=rm_cliplaunch
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --constraint=ib_dj
#SBATCH --exclude=compute-0-[284,348,356]
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Clipped pair (decisions 12-12): check the dry run (clip_check.py), set C, and launch both full runs + eval gates if PASS and
# /scratch200 has >= 65 GB free. Submit with --dependency=afterany:<dry nosac>:<dry sac> (so a crashed dry run is reported too).
set -uo pipefail
cd ~/SAC-SAR-SSL; source ~/sac-ssamba/env.sh; source scripts/space_guard.sh; source scripts/realman/status_alert.sh
X=/scratch200/yotams2/SAC-SAR-SSL; J=$X/exp/_dry_rm_clip/clip_check.json
"$PYTHON" -u scripts/realman/clip_check.py $X/exp/ssamba_pretrain $X/exp/_dry_rm_clip $J > $X/exp/_dry_rm_clip/clip_check.txt 2>&1; cat $X/exp/_dry_rm_clip/clip_check.txt
grep -q '^\[dry run\] PASS' $X/exp/_dry_rm_clip/clip_check.txt || { status_alert "CLIPPED PAIR: dry run FAIL or crashed, nothing launched; see /scratch200/yotams2/logs/rm_cliplaunch_${SLURM_JOB_ID}.out**"; exit 1; }
C=$("$PYTHON" -c "import json; print(repr(json.load(open('$J'))['clip']))")
space_guard 65 || { status_alert "CLIPPED PAIR: dry run PASS (C=$C) but < 65 GB free on /scratch200: NOT launched**"; exit 1; }
source scripts/realman/args.sh
export PRETRAIN_TAR=$RM_TAR EXCLUDE='compute-0-[18,53,58,282,283,284,291,300,376,419,420]'
L=""
declare -A PART=([nosac_rm]=ipd16_sac_rm_clip [sac_rm]=ipd16_nosac_rm_clip)
for a in nosac_rm sac_rm; do
	l=ipd16_${a}_clip; v=ARGS_${a^^}; eval "args=(\"\${$v[@]}\")"
	j=$(STOP_WITH=${PART[$a]} sbatch --parsable --exclude="$EXCLUDE" --job-name=$l scripts/ssamba_spatial_pretrain.sbatch $l "${args[@]}" "${CLIP_EXTRA[@]}" --clip-grad-norm "$C")
	g=$(sbatch --parsable --dependency=afterany:$j scripts/pretrain_gate.sbatch $X/exp/ssamba_pretrain/$l $j scripts/realman/evals_clip.sh)
	echo "$l: run $j, eval gate $g"; L="$L $l run $j gate $g;"
done
status_alert "CLIPPED PAIR LAUNCHED: C = $C (dry-run grad norms in $J);$L**"
