#!/bin/bash
# rs2seg / rs2segW (Yotam 2026-12-02 12:45 / 13:55; branch file): fine-tune ipd16_sac 10 ep with lambda_clip * sum clip CKA(L5, L13) + lambda_seg *
# within-clip segment CKA(L13). Needs a passed rs2seg_dryrun (its rule json). From the SAC-SAR-SSL root:
#   [DRY=1] bash scripts/launch_rs2seg.sh
set -euo pipefail
source scripts/space_guard.sh
source scripts/rs2seg_args.sh
export EXCLUDE=${EXCLUDE:-compute-0-[18,53,58,291,300,376,419,420]}
P=/scratch200/yotams2/SAC-SAR-SSL/exp/ssamba_pretrain
# branch by the pre-registered swap rule (Yotam 12-02 13:55), written after the §2 R² diagnostic: rs2seg | rs2segW
[ -f "$RS2SEG_BRANCH" ] || { echo "no $RS2SEG_BRANCH (swap rule not decided): refusing"; exit 1; }
L=$(tr -d '[:space:]' < "$RS2SEG_BRANCH")
case $L in
	rs2seg) A=("${RS2SEG_ARGS[@]}"); RULE=$RS2SEG_RULE ;;
	rs2segW) [ -f "$RS2SEGW_PASS" ] || { echo "rs2segW chosen but its dry run has not passed: refusing"; exit 1; }
		A=("${RS2SEGW_ARGS[@]}"); RULE=$RS2SEGW_RULE ;;
	*) echo "bad branch '$L'"; exit 1 ;;
esac
[ ! -e "$P/$L" ] || { echo "$P/$L exists: refusing"; exit 1; }
LAM_SEG=$(python3 -c "import json;print(json.load(open('$RULE'))['seg_lambda'])")
echo "$L: lambda_clip $LAM_CLIP lambda_seg $LAM_SEG"
if [ -n "${DRY:-}" ]; then echo "sbatch ssamba_spatial_pretrain.sbatch $L ${A[*]} --seg-lambda $LAM_SEG"; exit 0; fi
space_guard
j=$(sbatch --parsable --exclude="$EXCLUDE" --job-name=$L scripts/ssamba_spatial_pretrain.sbatch $L "${A[@]}" --seg-lambda "$LAM_SEG")
g=$(RS2_RUN=$L sbatch --parsable --export=ALL --dependency=afterany:$j scripts/pretrain_gate.sbatch $P/$L $j scripts/evals/rs2.sh)
w=$(sbatch --parsable scripts/rs2_ep1_watch.sbatch $P/$L $L)
echo "$L piece $j, eval gate $g, epoch-1 eval watcher $w"
