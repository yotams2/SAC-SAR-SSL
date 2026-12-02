#!/bin/bash
# rs2seg (Yotam 2026-12-02 12:45): fine-tune ipd16_sac 10 ep with lambda_clip * sum clip CKA(L5, L13) + lambda_seg *
# within-clip segment CKA(L13). Needs a passed rs2seg_dryrun (its rule json). From the SAC-SAR-SSL root:
#   [DRY=1] bash scripts/launch_rs2seg.sh
set -euo pipefail
source scripts/space_guard.sh
source scripts/rs2seg_args.sh
export EXCLUDE=${EXCLUDE:-compute-0-[18,53,58,291,300,376,419,420]}
P=/scratch200/yotams2/SAC-SAR-SSL/exp/ssamba_pretrain
L=rs2seg
[ ! -e "$P/$L" ] || { echo "$P/$L exists: refusing"; exit 1; }
LAM_SEG=$(python3 -c "import json;print(json.load(open('$RS2SEG_RULE'))['seg_lambda'])")
echo "$L: lambda_clip $LAM_CLIP lambda_seg $LAM_SEG"
if [ -n "${DRY:-}" ]; then echo "sbatch ssamba_spatial_pretrain.sbatch $L ${RS2SEG_ARGS[*]} --seg-lambda $LAM_SEG"; exit 0; fi
space_guard
j=$(sbatch --parsable --exclude="$EXCLUDE" --job-name=$L scripts/ssamba_spatial_pretrain.sbatch $L "${RS2SEG_ARGS[@]}" --seg-lambda "$LAM_SEG")
g=$(RS2_RUN=$L sbatch --parsable --export=ALL --dependency=afterany:$j scripts/pretrain_gate.sbatch $P/$L $j scripts/evals/rs2.sh)
w=$(sbatch --parsable scripts/rs2_ep1_watch.sbatch $P/$L $L)
echo "$L piece $j, eval gate $g, epoch-1 eval watcher $w"
