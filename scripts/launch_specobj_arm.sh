#!/bin/bash
# New RQ3 arm, seed 1 (2026-12-02): ARM=C2IT2|C3 PREREQ=<labels / mfcc job>. Dry run (afterok prereq; 40 steps + config
# diff vs specobj_c2) -> training (afterok) -> eval gate -> scripts/evals/specobj.sh (nice 100).
# Usage, from the SAC-SAR-SSL root: ARM=C3 PREREQ=<id> [DRY=1] bash scripts/launch_specobj_arm.sh
set -euo pipefail
source scripts/space_guard.sh
source scripts/specobj_args.sh
export EXCLUDE=${EXCLUDE:-compute-0-[18,53,58,282,291,300,376,419,420]}
X=/scratch200/yotams2/SAC-SAR-SSL
export TRAINER=spec_objective_pretrain.py PAIRED_TAR=$X/data/MicSig/simu_pretrain.tar
RUN=specobj_${ARM,,}
eval "A=(\"\${ARGS_${ARM:?}[@]}\")"
[ ! -e "$X/exp/joint_pretrain/$RUN" ] || { echo "$RUN exists: refusing"; exit 1; }
if [ -n "${DRY:-}" ]; then echo "$RUN: swap_pretrain.sbatch $RUN ${A[*]} (after ${PREREQ:-nothing})"; exit 0; fi
space_guard
d=$(sbatch --parsable ${PREREQ:+--dependency=afterok:$PREREQ} scripts/specobj_arm_dryrun.sbatch "$ARM")
a=$(sbatch --parsable --dependency=afterok:$d --exclude="$EXCLUDE" --job-name=$RUN scripts/swap_pretrain.sbatch $RUN "${A[@]}")
g=$(SPECOBJ_RUN=$RUN sbatch --parsable --export=ALL --dependency=afterany:$a scripts/pretrain_gate.sbatch $X/exp/joint_pretrain/$RUN $a scripts/evals/specobj.sh)
echo "$RUN: dry run $d, piece $a, eval gate $g"
