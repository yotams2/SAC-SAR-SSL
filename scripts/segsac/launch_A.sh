#!/bin/bash
# segSAC Phase 2A (Yotam 12-07 11:15; decisions c248295): WSJ0 runs specobj_segsac_r{1,025,25} = specobj_c2 recipe +
# segSAC with lambda = r / median grad ratio (exp/segsac/seg_sac_rule_dtw.json); each followed by the standard eval gate
# (scripts/evals/specobj.sh: SC2 / SID / ER probes + leakage + attn1, nice 100). Refuses unless the dry run PASSED with the
# DTW cue under 50 % of the step time. Usage, from the SAC-SAR-SSL root: bash scripts/segsac/launch_A.sh [r ...] (default 1 0.25 2.5)
set -euo pipefail
source scripts/space_guard.sh; source scripts/specobj_args.sh
X=/scratch200/yotams2/SAC-SAR-SSL; S=$X/exp/segsac
python3 -c "import json,sys;d=json.load(open('$S/dryrun_dtw.json'));sys.exit(0 if d['PASS'] and not d['DTW_OVER_HALF_STEP'] else 1)" \
	|| { echo "dry run not PASS (or DTW > 50 % of step): refusing"; exit 1; }
export EXCLUDE=compute-0-[18,53,58,282,291,300,376,419,420] TRAINER=spec_objective_pretrain.py PAIRED_TAR=$X/data/MicSig/simu_pretrain.tar
for r in ${@:-1 0.25 2.5}; do
	RUN=specobj_segsac_r${r/./}
	[ ! -e "$X/exp/joint_pretrain/$RUN" ] || { echo "$RUN exists: refusing"; exit 1; }
	LAM=$(python3 -c "import json;print(json.load(open('$S/seg_sac_rule_dtw.json'))['lambda_for_share']['$(python3 -c "print(float('$r'))")'])")
	space_guard
	a=$(sbatch --parsable --exclude="$EXCLUDE" --job-name=$RUN scripts/swap_pretrain.sbatch $RUN "${ARGS_SEGSAC[@]}" --seg-sac-lambda "$LAM")
	g=$(SPECOBJ_RUN=$RUN sbatch --parsable --export=ALL --dependency=afterany:$a scripts/pretrain_gate.sbatch $X/exp/joint_pretrain/$RUN $a scripts/evals/specobj.sh)
	echo "$RUN: r $r lambda $LAM, piece $a, eval gate $g"
done
