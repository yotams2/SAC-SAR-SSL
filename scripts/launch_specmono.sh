#!/bin/bash
# RQ3 (Yotam 2026-12-01): spectral encoder ALONE with the original mono SSAMBA front end (kaldi fbank 25 / 10 ms,
# 128 mel, mid channel, 16x16 patches = 160-ms columns, SSAMBA patch masking 122 / 208), own MPG x10 + MPC x1
# (Pilot A's weights), 10 ep, unpaired-4s v1, seed 1: code/stage2_pretrain.py --spec-only. Compare with Pilot A
# spectral (pilotA_spec, 10 ep, hop-256 / 256-ms columns) and the mono amba seeds on binaural mid.
# Waits for the dry run (afterok) and for A2 ipd3_nosac to end (max 2 GPU training jobs).
# Usage, from the SAC-SAR-SSL root: DRYRUN_JOB=<id> AFTER=<job> [DRY=1] bash scripts/launch_specmono.sh
set -euo pipefail
source scripts/space_guard.sh
export EXCLUDE=${EXCLUDE:-compute-0-[18,53,58,291,300,376,419,420]}
X=/scratch200/yotams2/SAC-SAR-SSL
export TRAINER=stage2_pretrain.py PAIRED_TAR=$X/data/MicSig/simu_pretrain.tar
ARGS=(--spec-only --own-scale 1 --nepoch 10 --seed 1 --snapshot-epochs 2 5)
DEP="afterok:${DRYRUN_JOB:?}${AFTER:+,afterany:$AFTER}"
[ ! -e "$X/exp/joint_pretrain/specmono10" ] || { echo "specmono10 exists: refusing"; exit 1; }
if [ -n "${DRY:-}" ]; then
	echo "sbatch --dependency=$DEP --exclude=$EXCLUDE --job-name=specmono10 scripts/swap_pretrain.sbatch specmono10 ${ARGS[*]}"
	exit 0
fi
space_guard
a=$(sbatch --parsable --dependency=$DEP --exclude="$EXCLUDE" --job-name=specmono10 scripts/swap_pretrain.sbatch specmono10 "${ARGS[@]}")
ga=$(sbatch --parsable --dependency=afterany:$a scripts/pretrain_gate.sbatch $X/exp/joint_pretrain/specmono10 $a scripts/evals/specmono10.sh)
echo "specmono10 piece $a, eval gate $ga"
