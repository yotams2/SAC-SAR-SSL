#!/bin/bash
# B2 shuffled-cue control (Yotam 2026-12-02 21:25): ipd16_sacshuf = ipd16_sac exactly (1x unpaired-4s v1, 30 ep,
# lambda 0.02, sigma 0.613, tau 0.15, seed 1) except --sac-shuffle-seed: the 5-cue vectors are permuted across clips
# by ONE fixed dataset-level permutation (torch.randperm, Generator seed SHUF_SEED; train and val each), saved in the
# exp dir. Evals (frozen, nice 100) through pretrain_gate -> scripts/evals/sacshuf.sh. Run after a passed dry run
# (scripts/sacshuf_dryrun.sbatch). Usage, from the SAC-SAR-SSL root: [DRY=1] bash scripts/launch_sacshuf.sh
set -euo pipefail
source scripts/space_guard.sh
X=/scratch200/yotams2/SAC-SAR-SSL/exp/ssamba_pretrain
L=ipd16_sacshuf
SHUF_SEED=20261202
export EXCLUDE=${EXCLUDE:-compute-0-[18,53,58,282,283,284,291,300,376,419,420]}
[ ! -e "$X/$L" ] || { echo "$X/$L exists: refusing"; exit 1; }
ARGS=(--sac-lambda 0.02 --sac-shuffle-seed $SHUF_SEED)
if [ -n "${DRY:-}" ]; then echo "sbatch --exclude=$EXCLUDE scripts/ssamba_spatial_pretrain.sbatch $L ${ARGS[*]}"; exit 0; fi
space_guard
j=$(sbatch --parsable --exclude="$EXCLUDE" --job-name=$L scripts/ssamba_spatial_pretrain.sbatch $L "${ARGS[@]}")
g=$(sbatch --parsable --dependency=afterany:$j scripts/pretrain_gate.sbatch $X/$L $j scripts/evals/sacshuf.sh)
echo "$L piece $j, eval gate $g"
