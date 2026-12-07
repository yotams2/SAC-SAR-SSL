#!/bin/bash
# segSAC Phase 2B (Yotam 12-07 11:15 / 12:08): pretraining on UNLABELLED SC2 train audio, 3,900 steps, seed 1:
# specobj_c2sc2 (C2 recipe, k-means refit on SC2), specobj_segsc2_r1 (+ segSAC, lambda(r = 1) from the SC2 rule),
# specobj_clipsc2 (+ clip SAC, C4p recipe, lambda_c = 0.5 / median r from the SC2 rule). Each + the standard eval gate.
# Refuses an arm unless exp/segsac/dryB_<arm>.json PASSED. Usage, from the SAC-SAR-SSL root: bash scripts/segsac/launch_B.sh [c2 seg clip]
set -euo pipefail
source scripts/space_guard.sh; source scripts/specobj_args.sh
X=/scratch200/yotams2/SAC-SAR-SSL; S=$X/exp/segsac
export EXCLUDE=compute-0-[18,53,58,282,291,300,376,419,420] TRAINER=spec_objective_pretrain.py PAIRED_TAR=$SC2TAR
for arm in ${@:-c2 seg clip}; do
	python3 -c "import json,sys;sys.exit(0 if json.load(open('$S/dryB_$arm.json'))['PASS'] else 1)" || { echo "$arm: dry run not PASS: refusing"; continue; }
	case $arm in
	c2) RUN=specobj_c2sc2; A=("${ARGS_C2SC2[@]}");;
	seg) RUN=specobj_segsc2_r1; A=("${ARGS_SEGSC2[@]}" --seg-sac-lambda "$(python3 -c "import json;print(json.load(open('$S/seg_sac_rule_sc2.json'))['lambda_for_share']['1.0'])")");;
	clip) RUN=specobj_clipsc2; A=("${ARGS_CLIPSC2[@]}" --clip-sac-lambda "$(python3 -c "import json;print(json.load(open('$S/clip_sac_rule_sc2.json'))['lambda'])")");;
	esac
	[ ! -e "$X/exp/joint_pretrain/$RUN" ] || { echo "$RUN exists: refusing"; exit 1; }
	space_guard
	a=$(sbatch --parsable --exclude="$EXCLUDE" --job-name=$RUN scripts/swap_pretrain.sbatch $RUN "${A[@]}")
	g=$(SPECOBJ_RUN=$RUN sbatch --parsable --export=ALL --dependency=afterany:$a scripts/pretrain_gate.sbatch $X/exp/joint_pretrain/$RUN $a scripts/evals/specobj.sh)
	echo "$RUN: ${A[*]: -2}, piece $a, eval gate $g"
done
