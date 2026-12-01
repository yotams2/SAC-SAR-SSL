#!/bin/bash
# Reverse stage 2 (a) room check (2026-12-01): frozen TDOA / T60 / DRR / C50 / ABS (lineareval R8, 20 ep, as every
# spatial row) on WavLM Base+ pooled layers L5 / L10 / L13, their residuals after the SAC cues, and random-init L5 / L13.
# One job per model, nice 100, after the precompute job (DEP=<wavlm_pool job>). From the SAC-SAR-SSL root.
set -euo pipefail
T=/scratch200/yotams2/SAC-SAR-SSL/exp/wavlm_targets
for spec in L5 L10 L13 L5:resid=$T/wavlm_resid.npz L10:resid=$T/wavlm_resid.npz L13:resid=$T/wavlm_resid.npz random:L5 random:L13; do
	lab=wavlm_$(echo "$spec" | sed -e 's/:resid=.*/r/' -e 's/random:/rand/')
	CLEAN_FROZEN_CKPT=1 EVAL_TASKS="TDOA T60 DRR C50 ABS" EXTRA_ARGS="--upstream wavlm --joint-ckpt $spec" \
		sbatch --parsable --nice=100 ${DEP:+--dependency=afterok:$DEP} --job-name=$lab \
		scripts/ssamba_spatial_snapshot_eval.sbatch "$T/info.json" "$lab" lineareval
done
