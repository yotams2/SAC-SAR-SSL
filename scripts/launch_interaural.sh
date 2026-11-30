#!/bin/bash
# Interaural-only spatial encoder pilot (Yotam 2026-11-30; card results/journal/cards/EXP-20261130-interaural.md):
#   A1 ipd3_sac    --input ipd3 --sac-lambda 0.02   (= ipd16_sac without the log|L| channel)
#   A2 ipd3_nosac  --input ipd3                     (= ipd16_nosac without the log|L| channel)
# Everything else = ipd16_sac's recorded args.json (trainer defaults: 50k train, bs 128, lr 4e-4, 30 ep, mask 150,
# 10 MPG + 1 MPC, SAC sigma 0.613 / tau 0.15, seed 1), unpaired-4s v1. Checked here against the args.json files.
# Evals (frozen, nice 100) through pretrain_gate -> scripts/evals/interaural_<arm>.sh.
# Usage, from the SAC-SAR-SSL root: [DRY=1] bash scripts/launch_interaural.sh
set -euo pipefail
source scripts/space_guard.sh
X=/scratch200/yotams2/SAC-SAR-SSL/exp/ssamba_pretrain
export EXCLUDE=${EXCLUDE:-compute-0-[18,53,58,291,300,376,419,420]}
[ -s /scratch200/yotams2/SAC-SAR-SSL/data/MicSig/simu_pretrain.tar.index.json ] || { echo "tar index missing"; exit 1; }
for l in ipd3_sac ipd3_nosac; do [ ! -e "$X/$l" ] || { echo "$X/$l exists: refusing"; exit 1; }; done
A1=(--input ipd3 --sac-lambda 0.02)
A2=(--input ipd3)
if [ -n "${DRY:-}" ]; then
	echo "sbatch --exclude=$EXCLUDE scripts/ssamba_spatial_pretrain.sbatch ipd3_sac ${A1[*]}"
	echo "sbatch --exclude=$EXCLUDE scripts/ssamba_spatial_pretrain.sbatch ipd3_nosac ${A2[*]}"
	exit 0
fi
space_guard
for arm in "ipd3_sac:A1" "ipd3_nosac:A2"; do
	l=${arm%%:*}; v=${arm##*:}; eval "args=(\"\${$v[@]}\")"
	j=$(sbatch --parsable --exclude="$EXCLUDE" --job-name=$l scripts/ssamba_spatial_pretrain.sbatch $l "${args[@]}")
	g=$(sbatch --parsable --dependency=afterany:$j scripts/pretrain_gate.sbatch $X/$l $j scripts/evals/interaural_${l#ipd3_}.sh)
	echo "$l piece $j, eval gate $g"
done
