#!/bin/bash
# Interaural-only pilot evals (card EXP-20261130-interaural), all FROZEN, nice 100 (current code, ipd16_sac's protocol):
#   spatial: TDOA T60 DRR, then C50 ABS (two jobs; lineareval, R8, 20 ep, lr 1e-3 / 1e-4), --ssamba-input ipd3;
#   speech: SC2 / SID / ER (pretrain_probe --input_repr ipd16; the loader takes ipd3 from the checkpoint's meta;
#   readout as ipd16_sac's: 4.112-s windows, SC2 mean over patches, SID / ER 16 row means concatenated).
#   IA_RANDOM=1: + the random-init interaural-only encoder (seed 0, this run's channel statistics) on the speech probes.
set -euo pipefail
NICE=${NICE:-100}
X=/scratch200/yotams2/SAC-SAR-SSL/exp/ssamba_pretrain
RUN=$IA_RUN; L=$IA_LABEL
CK=$X/$RUN/encoder_final.pth
[ -f "$CK" ] || { echo "no $CK"; exit 1; }
for tasks in "TDOA T60 DRR" "C50 ABS"; do
	CLEAN_FROZEN_CKPT=1 EVAL_TASKS="$tasks" EXTRA_ARGS="--ssamba-input ipd3" sbatch --parsable --nice=$NICE \
		--job-name=${L}_$(echo $tasks | tr ' ' '_') scripts/ssamba_spatial_snapshot_eval.sbatch "$CK" "$L" lineareval
done
models=("$CK"); [ -n "${IA_RANDOM:-}" ] && models+=(random)
(cd ~/sac-ssamba && sbatch --parsable --nice=$NICE --job-name=${RUN}_probe scripts/ipd16_probe.sbatch \
	/scratch200/yotams2/sac-ssamba/exp/_probes/${RUN}_probe.jsonl "--tasks sc2,sid,iemocap" "${models[@]}")
