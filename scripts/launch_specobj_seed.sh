#!/bin/bash
# Seed replicate of an RQ3 objective arm (2026-12-01): ARM=C1|C2 SEED=<n>. Dry run (40 steps + config diff vs the
# seed-1 run: only seed may differ) -> training (afterok) -> eval gate -> scripts/evals/specobj.sh (nice 100).
# Usage, from the SAC-SAR-SSL root: ARM=C1 SEED=2 [DRY=1] bash scripts/launch_specobj_seed.sh
set -euo pipefail
source scripts/space_guard.sh
source scripts/specobj_args.sh
export EXCLUDE=${EXCLUDE:-compute-0-[18,53,58,291,300,376,419,420]}
X=/scratch200/yotams2/SAC-SAR-SSL
export TRAINER=spec_objective_pretrain.py PAIRED_TAR=$X/data/MicSig/simu_pretrain.tar
REF=specobj_${ARM,,}; RUN=${REF}_s${SEED:?}
eval "A=(\"\${ARGS_${ARM:?}[@]}\")"
case $ARM in C4|C4P) A+=(--clip-sac-lambda "$(python3 -c "import json;print(json.load(open('/scratch200/yotams2/SAC-SAR-SSL/exp/_${ARM,,}_clip_sac_rule.json'))['lambda'])")") ;; esac  # C4 / C4p seed 2 (12-02): seed 1's lambda_c
[ ! -e "$X/exp/joint_pretrain/$RUN" ] || { echo "$RUN exists: refusing"; exit 1; }
[ -f "$X/exp/joint_pretrain/$REF/args.json" ] || { echo "no $REF/args.json"; exit 1; }
if [ -n "${DRY:-}" ]; then echo "$RUN: swap_pretrain.sbatch $RUN ${A[*]} --seed $SEED (ref $REF)"; exit 0; fi
space_guard
d=$(sbatch --parsable scripts/specobj_seed_dryrun.sbatch "$ARM" "$SEED" "$REF")
a=$(sbatch --parsable --dependency=afterok:$d --exclude="$EXCLUDE" --job-name=$RUN scripts/swap_pretrain.sbatch $RUN "${A[@]}" --seed "$SEED")
g=$(SPECOBJ_RUN=$RUN sbatch --parsable --export=ALL --dependency=afterany:$a scripts/pretrain_gate.sbatch $X/exp/joint_pretrain/$RUN $a scripts/evals/specobj.sh)
echo "$RUN: dry run $d, piece $a, eval gate $g"
