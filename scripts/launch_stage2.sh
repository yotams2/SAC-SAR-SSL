#!/bin/bash
# Stage 2 of the unprivileged two-stage pilot (Yotam 2026-11-30; card results/journal/cards/EXP-20261130-stage2.md):
# spectral encoder (original mono SSAMBA front end) next to the FROZEN stage-1 spatial encoder (ipd16_sac), 10 ep,
# unpaired-4s v1 (simu_pretrain.tar, as stage 1), code/stage2_pretrain.py through swap_pretrain.sbatch (12-h pieces).
#   S2a  stage2_s2a  --hsic-lambda 0                      now
#   S2b  stage2_s2b  --hsic-lambda W, W = 0.5 / median r  by scripts/stage2_s2b_gate.sbatch, once S2a has logged
#        r_hsic (= |grad CKA| / |grad 10 x dec| on the spectral encoder) at steps 200-300 (after the 195-step warm-up)
# Evals (nice 100) follow each run through pretrain_gate.sbatch -> scripts/evals/stage2_<arm>.sh.
# Usage, from the SAC-SAR-SSL root: [DRY=1] bash scripts/launch_stage2.sh
set -euo pipefail
source scripts/space_guard.sh
export EXCLUDE=${EXCLUDE:-compute-0-[18,53,58,291,300,376,419,420]}  # V100 (300) and the project exclude list; passed to chained pieces + the gate
X=/scratch200/yotams2/SAC-SAR-SSL
export TRAINER=stage2_pretrain.py PAIRED_TAR=$X/data/MicSig/simu_pretrain.tar
SPAT=$X/exp/ssamba_pretrain/ipd16_sac/encoder_final.pth
COMMON=(--spat-ckpt "$SPAT" --nepoch 10 --seed 1 --snapshot-epochs 2 5)
[ -s "$PAIRED_TAR.index.json" ] || { echo "no $PAIRED_TAR.index.json"; exit 1; }
[ -f "$SPAT" ] || { echo "no $SPAT"; exit 1; }
for a in s2a s2b; do [ ! -e "$X/exp/joint_pretrain/stage2_$a" ] || { echo "stage2_$a exists: refusing"; exit 1; }; done
if [ -n "${DRY:-}" ]; then
	echo "TRAINER=$TRAINER PAIRED_TAR=$PAIRED_TAR sbatch --job-name=s2a scripts/swap_pretrain.sbatch stage2_s2a ${COMMON[*]} --hsic-lambda 0"
	echo "sbatch scripts/stage2_s2b_gate.sbatch <s2a job>   # -> stage2_s2b ${COMMON[*]} --hsic-lambda <W>"
	exit 0
fi
space_guard
a=$(sbatch --parsable --exclude="$EXCLUDE" --job-name=s2a scripts/swap_pretrain.sbatch stage2_s2a "${COMMON[@]}" --hsic-lambda 0)
ga=$(sbatch --parsable --dependency=afterany:$a scripts/pretrain_gate.sbatch $X/exp/joint_pretrain/stage2_s2a $a scripts/evals/stage2_s2a.sh)
g=$(sbatch --parsable scripts/stage2_s2b_gate.sbatch $a "${COMMON[@]}")
echo "S2a piece $a, eval gate $ga; S2b weight gate $g"
