#!/bin/bash
# RQ3 reframed (Yotam 2026-12-01 evening): same backbone / front end / data / 10 ep / schedule as specmono10, only the
# spectral objective changes. C1 specobj_c1 = MAE-style (mask 0.8, visible-only encoder, 8 x 512 decoder);
# C2 specobj_c2 = HuBERT iteration 1 (k-means 100 on 39-dim MFCC frames, 13 / 26 columns masked).
# Chain: k-means labels (LABELS_JOB, CPU) -> dry run (checks + 40 steps per arm + config diff vs specmono10) -> both
# trainings (afterok dry run) -> eval gates -> scripts/evals/specobj.sh (nice 100).
# Usage, from the SAC-SAR-SSL root: LABELS_JOB=<id> [DRY=1] bash scripts/launch_specobj.sh
set -euo pipefail
source scripts/space_guard.sh
source scripts/specobj_args.sh
export EXCLUDE=${EXCLUDE:-compute-0-[18,53,58,291,300,376,419,420]}
X=/scratch200/yotams2/SAC-SAR-SSL
export TRAINER=spec_objective_pretrain.py PAIRED_TAR=$X/data/MicSig/simu_pretrain.tar
for r in specobj_c1 specobj_c2; do [ ! -e "$X/exp/joint_pretrain/$r" ] || { echo "$r exists: refusing"; exit 1; }; done
if [ -n "${DRY:-}" ]; then
	echo "dry run: sbatch ${LABELS_JOB:+--dependency=afterok:$LABELS_JOB} scripts/specobj_dryrun.sbatch"
	echo "C1: swap_pretrain.sbatch specobj_c1 ${ARGS_C1[*]}"
	echo "C2: swap_pretrain.sbatch specobj_c2 ${ARGS_C2[*]}"
	exit 0
fi
space_guard
d=$(sbatch --parsable ${LABELS_JOB:+--dependency=afterok:$LABELS_JOB} scripts/specobj_dryrun.sbatch)
for arm in C1 C2; do
	r=specobj_${arm,,}
	eval "A=(\"\${ARGS_${arm}[@]}\")"
	a=$(sbatch --parsable --dependency=afterok:$d --exclude="$EXCLUDE" --job-name=$r scripts/swap_pretrain.sbatch $r "${A[@]}")
	g=$(SPECOBJ_RUN=$r sbatch --parsable --export=ALL --dependency=afterany:$a scripts/pretrain_gate.sbatch $X/exp/joint_pretrain/$r $a scripts/evals/specobj.sh)
	echo "$arm: piece $a, eval gate $g"
done
echo "dry run $d"
