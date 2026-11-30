#!/bin/bash
# Stage-2 evals (card results/journal/cards/EXP-20261130-stage2.md), all FROZEN, nice 100 (NICE overrides):
#   spectral encoder (final) on SC2 / SID / ER (pretrain_probe --input_repr stage2_spec, readout a = the probe's current
#   readout: SC2 mean over tokens, SID / ER row means concatenated) and on TDOA / T60 / DRR (leakage, run_downstream
#   --upstream stage2spec, R8, 20 ep, lr 1e-3 / 1e-4, as every spatial row).
#   S2_RANDOM=1: + the random-init rows of this front end (seed 0, the run's input statistics) on the same tasks.
#   S2_HELDOUT=1: + held-out debiased CKA / decoder-shuffle test over both arms (scripts/stage2_heldout.sbatch).
# Wrappers: stage2_s2a.sh, stage2_s2b.sh (run by pretrain_gate.sbatch from the SAC-SAR-SSL root).
set -euo pipefail
NICE=${NICE:-100}
source scripts/evals/common.sh
RUN=$S2_RUN; L=$S2_LABEL
SPEC=$J/$RUN/spec_encoder_final.pth
[ -f "$SPEC" ] || { echo "no $SPEC"; exit 1; }
spatial ${L}_spec_on_spatial "$SPEC" ${L}_spec_on_spatial "--upstream stage2spec --joint-ckpt $SPEC"
probe ${L}_spec_probe ${L}_spec_probe.jsonl "--tasks sc2,sid,iemocap --input_repr stage2_spec" "$SPEC"
if [ -n "${S2_RANDOM:-}" ]; then
	spatial stage2rand_spec_on_spatial "$SPEC" stage2rand_spec_on_spatial "--upstream stage2spec --joint-ckpt random:$SPEC"
	probe stage2rand_spec_probe stage2rand_spec_probe.jsonl "--tasks sc2,sid,iemocap --input_repr stage2_spec" "random:$SPEC"
fi
if [ -n "${S2_HELDOUT:-}" ]; then
	sbatch --parsable --nice=$NICE scripts/stage2_heldout.sbatch
fi
