#!/bin/bash
# Training-length analysis §4 (Yotam 12-05 16:36): EVAL-ONLY reads of the existing intermediate checkpoints of the
# 30-ep runs, standard frozen protocol, all jobs nice 100. No training. Labels sit next to each run's final rows.
#   ssamba spatial (constant LR, so epoch 10 == a 10-ep run of the same recipe): epoch-10 snapshots of ipd16_nosac,
#     ipd16_sac (TDOA / T60 already read 11-14 under pre_*_ep10: only DRR C50 ABS + speech here), ipd16_sacshuf,
#     ipd3_sac, ipd3_nosac (all 5 spatial + speech).
#   joint (cosine schedule over 30 ep, so epoch 10 / 20 are MID-schedule, not 10-ep runs): pilotC30_v2r epoch10 / epoch20
#     (spatial encoder on 5 spatial tasks, spectral encoder on SC2 / SID / ER), v1bA30noanc s1 / s2 best-val checkpoints
#     (epochs 27 / 23 by the val log).
# Usage, from the SAC-SAR-SSL root: bash scripts/evals/training_length_ckpts.sh [--dry]
set -euo pipefail
DRY=${1:-}
NICE=100
X=/scratch200/yotams2/SAC-SAR-SSL/exp/ssamba_pretrain
J=/scratch200/yotams2/SAC-SAR-SSL/exp/joint_pretrain
PROBES=/scratch200/yotams2/sac-ssamba/exp/_probes
run() { if [ -n "$DRY" ]; then echo "DRY: $*"; else "$@"; fi; }
sp() {  # <label> <ckpt> "<tasks>" [extra run_downstream args]
	[ -f "$2" ] || { echo "missing $2"; exit 1; }
	local id
	id=$(run env CLEAN_FROZEN_CKPT=1 EVAL_TASKS="$3" EXTRA_ARGS="${4:-}" sbatch --parsable --nice=$NICE \
		--job-name=tl_${1}_$(echo $3 | tr ' ' '_') scripts/ssamba_spatial_snapshot_eval.sbatch "$2" "$1" lineareval)
	echo "spatial $1 [$3] $id"
}
pr() {  # <out name> "<probe args>" <model>
	[ -f "$3" ] || { echo "missing $3"; exit 1; }
	local id
	id=$(cd ~/sac-ssamba && run sbatch --parsable --nice=$NICE --job-name=tl_$1 scripts/ipd16_probe.sbatch \
		"$PROBES/$1.jsonl" "--tasks sc2,sid,iemocap $2" "$3")
	echo "probe $1 $id"
}
# ssamba spatial, epoch 10
for r in nosac sac; do
	CK=$X/ipd16_$r/encoder_epoch10.pth   # byte-identical to eval_ep10.pth, which the 11-14 TDOA / T60 reads loaded
	sp pre_${r}_ep10 $CK "DRR C50 ABS"
	pr ipd16_${r}_ep10_probe "" $CK
done
CK=$X/ipd16_sacshuf/encoder_epoch10.pth
sp sacshuf_ep10 $CK "TDOA T60 DRR"; sp sacshuf_ep10 $CK "C50 ABS"; pr ipd16_sacshuf_ep10_probe "" $CK
for r in sac nosac; do
	CK=$X/ipd3_$r/encoder_epoch10.pth
	sp ia_${r}_ep10 $CK "TDOA T60 DRR" "--ssamba-input ipd3"; sp ia_${r}_ep10 $CK "C50 ABS" "--ssamba-input ipd3"
	pr ipd3_${r}_ep10_probe "" $CK
done
# joint: pilotC30_v2r epoch 10 / 20; v1bA30noanc s1 / s2 best
for t in epoch10 epoch20; do
	L=jointC30v2r_${t/epoch/ep}
	sp ${L}_spat $J/pilotC30_v2r/spat_encoder_$t.pth "TDOA T60 DRR"; sp ${L}_spat $J/pilotC30_v2r/spat_encoder_$t.pth "C50 ABS"
	pr ${L}_spec_probe "--input_repr joint_spec" $J/pilotC30_v2r/spec_encoder_$t.pth
done
for s in 1 2; do
	D=$J/pilotc_v1bA30noanc_l01_s$s; L=jointcv1bA30noancl01s${s}_best
	sp ${L}_spat $D/spat_encoder_best.pth "TDOA T60 DRR"; sp ${L}_spat $D/spat_encoder_best.pth "C50 ABS"
	pr ${L}_spec_probe "--input_repr joint_spec" $D/spec_encoder_best.pth
done
