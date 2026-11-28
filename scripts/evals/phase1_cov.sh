#!/bin/bash
# Phase 1 readout additions (Yotam 11-28) for one row: C50 + ABS (frozen lineareval, R8, as coverage_c50_abs_er.sh) on the
# spatial encoder, binaural IEMOCAP ER (fold 1, linear probe) on the spectral encoder. Labels <L>_spat (next to TDOA /
# T60 / DRR) and <L>_spec_er. Usage, from the SAC-SAR-SSL root: [NICE=100] bash scripts/evals/phase1_cov.sh <label> <run dir>
set -euo pipefail
L=$1; D=$2
N=(${NICE:+--nice=$NICE})
for f in $D/spec_encoder_final.pth $D/spat_encoder_final.pth; do [ -f $f ] || { echo "missing $f"; exit 1; }; done
echo "${L}_spat C50 ABS $(CLEAN_FROZEN_CKPT=1 EVAL_TASKS='C50 ABS' EXTRA_ARGS='' sbatch --parsable "${N[@]}" --job-name=cov_${L}_spat scripts/ssamba_spatial_snapshot_eval.sbatch $D/spat_encoder_final.pth ${L}_spat lineareval)"
echo "${L}_spec_er $(cd ~/sac-ssamba && sbatch --parsable "${N[@]}" --job-name=cov_${L}_spec_er scripts/ipd16_probe.sbatch /scratch200/yotams2/sac-ssamba/exp/_probes/${L}_spec_er.jsonl '--tasks iemocap --input_repr joint_spec' $D/spec_encoder_final.pth)"
