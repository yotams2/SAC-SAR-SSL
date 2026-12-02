#!/bin/bash
# B2 ipd16_sacshuf (Yotam 12-02 21:25): ipd16_sac's eval protocol, all FROZEN, nice 100: spatial TDOA T60 DRR, then
# C50 ABS (lineareval, R8, 20 ep, lr 1e-3 / 1e-4); speech SC2 / SID / ER (sac-ssamba ipd16_probe, as ipd16_sac).
set -euo pipefail
NICE=${NICE:-100}
X=/scratch200/yotams2/SAC-SAR-SSL/exp/ssamba_pretrain
RUN=ipd16_sacshuf; L=sacshuf_final
CK=$X/$RUN/encoder_final.pth
[ -f "$CK" ] || { echo "no $CK"; exit 1; }
for tasks in "TDOA T60 DRR" "C50 ABS"; do
	CLEAN_FROZEN_CKPT=1 EVAL_TASKS="$tasks" sbatch --parsable --nice=$NICE \
		--job-name=${L}_$(echo $tasks | tr ' ' '_') scripts/ssamba_spatial_snapshot_eval.sbatch "$CK" "$L" lineareval
done
(cd ~/sac-ssamba && sbatch --parsable --nice=$NICE --job-name=${RUN}_probe scripts/ipd16_probe.sbatch \
	/scratch200/yotams2/sac-ssamba/exp/_probes/${RUN}_probe.jsonl "--tasks sc2,sid,iemocap" "$CK")
