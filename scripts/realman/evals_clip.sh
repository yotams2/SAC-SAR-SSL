#!/bin/bash
# Eval of a finished clipped run (called by pretrain_gate.sbatch from the SAC-SAR-SSL root, EXP = the run dir): embed (GPU, nice 100), then
# report on CPU: probe_ci (TDOA rule + CIs, distance, DRR) + clip fraction (> 5 % -> STATUS alert).
set -euo pipefail
l=$(basename "$EXP")
E=$(sbatch --parsable --nice=100 scripts/realman/embed_probe.sbatch "$l")
sbatch --nice=100 --dependency=afterany:$E --job-name=rm_report scripts/realman/rm_report.sbatch "$l" "$E"
