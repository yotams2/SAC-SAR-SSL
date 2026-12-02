#!/bin/bash
# 2x data (Yotam 12-02 20:25 §3, 21:25, 23:09): ipd16_sac_2x / ipd16_nosac_2x = ipd16_sac / ipd16_nosac + the LibriSpeech
# half (--extra-tar simu_ls2x_pretrain.tar, 50,000 clips), 15 ep, lr patience 1 (deliberate: LR schedule matched in steps).
# Run after a passed dry run (scripts/ls2x_dryrun.sbatch) and geometry check. Evals: scripts/evals/ls2x_{S,N}.sh -> ls2x.sh (nice 100).
# Usage, from the SAC-SAR-SSL root: [DRY=1] bash scripts/launch_ls2x.sh
set -euo pipefail
source scripts/space_guard.sh
X=/scratch200/yotams2/SAC-SAR-SSL/exp/ssamba_pretrain
EXTRA=/scratch200/yotams2/SAC-SAR-SSL/data/MicSig/simu_ls2x_pretrain.tar
export EXCLUDE=${EXCLUDE:-compute-0-[18,53,58,282,283,284,291,300,376,419,420]}
[ -s "$EXTRA.index.json" ] || { echo "no index for $EXTRA"; exit 1; }
for l in ipd16_sac_2x ipd16_nosac_2x; do [ ! -e "$X/$l" ] || { echo "$X/$l exists: refusing"; exit 1; }; done
TWOX=(--extra-tar "$EXTRA" --nepoch 15 --lr-patience 1)
S=(--sac-lambda 0.02 "${TWOX[@]}"); N=("${TWOX[@]}")
if [ -n "${DRY:-}" ]; then echo "ipd16_sac_2x ${S[*]}"; echo "ipd16_nosac_2x ${N[*]}"; exit 0; fi
space_guard
for arm in "ipd16_sac_2x:S" "ipd16_nosac_2x:N"; do
	l=${arm%%:*}; v=${arm##*:}; eval "args=(\"\${$v[@]}\")"
	j=$(sbatch --parsable --exclude="$EXCLUDE" --job-name=$l scripts/ssamba_spatial_pretrain.sbatch $l "${args[@]}")
	g=$(sbatch --parsable --dependency=afterany:$j scripts/pretrain_gate.sbatch $X/$l $j scripts/evals/ls2x_${v}.sh)
	echo "$l piece $j, eval gate $g"
done
