#!/bin/bash
# Reverse stage 2 (b) evals (2026-12-01), all FROZEN, nice 100, ipd16_sac's protocol: spatial TDOA / T60 / DRR and C50 / ABS
# (lineareval R8, 20 ep, --ssamba-input ipd), speech SC2 / SID / ER (pretrain_probe --input_repr ipd16, same readout).
set -euo pipefail
NICE=${NICE:-100}
X=/scratch200/yotams2/SAC-SAR-SSL/exp/ssamba_pretrain
RUN=$RS2_RUN; L=${RUN}_final
CK=$X/$RUN/encoder_final.pth
[ -f "$CK" ] || { echo "no $CK"; exit 1; }
for tasks in "TDOA T60 DRR" "C50 ABS"; do
	CLEAN_FROZEN_CKPT=1 EVAL_TASKS="$tasks" EXTRA_ARGS="--ssamba-input ipd" sbatch --parsable --nice=$NICE \
		--job-name=${L}_$(echo $tasks | tr ' ' '_') scripts/ssamba_spatial_snapshot_eval.sbatch "$CK" "$L" lineareval
done
(cd ~/sac-ssamba && sbatch --parsable --nice=$NICE --job-name=${RUN}_probe scripts/ipd16_probe.sbatch \
	/scratch200/yotams2/sac-ssamba/exp/_probes/${RUN}_probe.jsonl "--tasks sc2,sid,iemocap" "$CK")
