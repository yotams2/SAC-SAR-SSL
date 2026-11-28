#!/bin/bash
# Phase 1 pilot readout (Yotam 11-28; called by the pretrain gate; RUN / L from scripts/launch_phase1.sh):
#   check 4 / D1 shuffle test with cross-scene donors on joint_final (per-frame components + P2's clip components),
#   ridge dump + probe (with the C v2 and V1b-A′-noanc dumps), C50 / ABS / ER (phase1_cov.sh), then Pilot C's eval set
#   (spatial TDOA / T60 / DRR, SC2 / SID, concat, leakage incl. spectral-on-T60 / DRR).
set -euo pipefail
RUN=${RUN:?}; L=${L:?}
export NICE=${NICE:-100}  # Yotam 11-28: pilot evals at nice 100 (common.sh, phase1_cov.sh)
N=(--nice=$NICE)
J=${JOINT_EXP:-/scratch200/yotams2/SAC-SAR-SSL/exp/joint_pretrain}
D=$J/$RUN
R=/scratch200/yotams2/SAC-SAR-SSL/exp/ridge
sbatch --parsable "${N[@]}" scripts/swap_shufdiag.sbatch /scratch200/yotams2/SAC-SAR-SSL/exp/shufdiag/$RUN.json ${L}_final=$D:joint_final.pth
rd=$(sbatch --parsable "${N[@]}" --job-name=ridge_dump_$L scripts/ridge_dump.sbatch $D/spec_encoder_final.pth $D/spat_encoder_final.pth $R/$L.npz)
sbatch --parsable "${N[@]}" --dependency=afterok:$rd scripts/ridge_probe.sbatch $R/ridge_$L.json jointCv2r=$R/jointCv2r.npz jointcv1bAnoancl01=$R/jointcv1bAnoancl01.npz $L=$R/$L.npz
bash scripts/evals/phase1_cov.sh $L $D
PC_RUN=$RUN PC_LABEL=$L exec bash scripts/evals/pilotC.sh
