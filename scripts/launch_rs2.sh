#!/bin/bash
# Reverse stage 2 (b): fine-tune ipd16_sac 10 ep with lambda_h * sum CKA(e, WavLM L). Needs a passed rs2_dryrun for the
# same VARIANT (its weight rule json). Usage, from the SAC-SAR-SSL root:
#   VARIANT=<name> HSIC="--hsic-layers 5,13 [--hsic-resid]" [DRY=1] bash scripts/launch_rs2.sh
set -euo pipefail
source scripts/space_guard.sh
source scripts/rs2_args.sh
export EXCLUDE=${EXCLUDE:-compute-0-[18,53,58,291,300,376,419,420]}
P=/scratch200/yotams2/SAC-SAR-SSL/exp/ssamba_pretrain
read -r -a H <<< "${HSIC:?}"
L=rs2ft_${VARIANT:?}
[ ! -e "$P/$L" ] || { echo "$P/$L exists: refusing"; exit 1; }
LAM=$(python3 -c "import json;print(json.load(open('$P/_rs2_rule_${VARIANT}.json'))['lambda'])")
echo "$L: lambda_h $LAM"
if [ -n "${DRY:-}" ]; then echo "sbatch ssamba_spatial_pretrain.sbatch $L ${RS2_ARGS[*]} ${H[*]} --hsic-lambda $LAM"; exit 0; fi
space_guard
j=$(sbatch --parsable --exclude="$EXCLUDE" --job-name=$L scripts/ssamba_spatial_pretrain.sbatch $L "${RS2_ARGS[@]}" "${H[@]}" --hsic-lambda "$LAM")
g=$(RS2_RUN=$L sbatch --parsable --export=ALL --dependency=afterany:$j scripts/pretrain_gate.sbatch $P/$L $j scripts/evals/rs2.sh)
w=$(sbatch --parsable scripts/rs2_ep1_watch.sbatch $P/$L $L)
echo "$L piece $j, eval gate $g, epoch-1 eval watcher $w"
