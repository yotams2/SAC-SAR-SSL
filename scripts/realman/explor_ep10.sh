#!/bin/bash
# EXPLORATORY (decisions 12-12): embed the epoch-10 checkpoints of nosac_rm_r2, sac_rm (+ original nosac_rm, context) into realman_probe_ep10,
# then probe_ci there with the equal-epoch ratios. No rule.
set -euo pipefail
cd ~/SAC-SAR-SSL; X=/scratch200/yotams2/SAC-SAR-SSL; O=$X/exp/realman_probe_ep10; mkdir -p $O
J=""; for m in ipd16_nosac_rm_r2@ep10 ipd16_sac_rm@ep10 ipd16_nosac_rm@ep10; do J="$J:$(EMB_OUT=$O sbatch --parsable --nice=100 scripts/realman/embed_probe.sbatch $m)"; done
sbatch --parsable --dependency=afterany$J --job-name=rm_ep10rep --export=ALL,EMB=$O scripts/realman/ep10_report.sbatch
