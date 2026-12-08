#!/bin/bash
# Data-scaling curve (Yotam 12-08 23:25; results decisions b005523): ipd16_{sac,nosac}_{d25,d50} on the nested stratified
# 1/4 and 1/2 subsets of the 1x clips; + the ls2x eval protocol (frozen TDOA T60 DRR / C50 ABS + speech leakage, nice 100).
# Run after a passed dry run (scripts/scaling/dryrun.sbatch). Usage, from the SAC-SAR-SSL root: [DRY=1] bash scripts/scaling/launch.sh
set -euo pipefail
source scripts/space_guard.sh; source scripts/scaling/args.sh
X=/scratch200/yotams2/SAC-SAR-SSL/exp/ssamba_pretrain
export EXCLUDE=${EXCLUDE:-compute-0-[18,53,58,282,283,284,291,300,376,419,420]}
for k in d25 d50; do [ -s $SUBSETS/1x_$k.txt ] || { echo "no $SUBSETS/1x_$k.txt"; exit 1; }; done
for l in ipd16_sac_d25 ipd16_nosac_d25 ipd16_sac_d50 ipd16_nosac_d50; do [ ! -e "$X/$l" ] || { echo "$X/$l exists: refusing"; exit 1; }; done
if [ -n "${DRY:-}" ]; then for a in SAC_D25 NOSAC_D25 SAC_D50 NOSAC_D50; do v=ARGS_$a; eval "echo $a \${$v[*]}"; done; exit 0; fi
space_guard
for a in sac_d25 nosac_d25 sac_d50 nosac_d50; do
	l=ipd16_$a; v=ARGS_${a^^}; eval "args=(\"\${$v[@]}\")"
	j=$(sbatch --parsable --exclude="$EXCLUDE" --job-name=$l scripts/ssamba_spatial_pretrain.sbatch $l "${args[@]}")
	g=$(sbatch --parsable --dependency=afterany:$j scripts/pretrain_gate.sbatch $X/$l $j scripts/scaling/evals_$a.sh)
	echo "$l piece $j, eval gate $g"
done
