#!/bin/bash
#SBATCH --job-name=rm_embed
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,282,283,284,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# RealMAN pilot step 2 (decisions 2026-12-09 08:08 / 15:15): embed the probe tar with MODEL, then rerun the TDOA probe over
# every embedding present (probe_tdoa.py prints the 3 rules once the 4 needed models are in). Submit with --nice=100.
# CPU models (gramt, pinnanet, ccsr, ccsr_sac) may run on the CPU pool: -p power-general-shared-pool --gres= --constraint=ib_dj
# usage: sbatch [--nice=100] scripts/realman/embed_probe.sbatch MODEL [--smoke N]
set -euo pipefail
source "$HOME/sac-ssamba/env.sh"
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src HF_HUB_OFFLINE=1
TAR=/scratch200/yotams2/SAC-SAR-SSL/data/MicSig/realman_probe.tar
OUT=${EMB_OUT:-/scratch200/yotams2/SAC-SAR-SSL/exp/realman_probe}  # EMB_OUT: exploratory dirs (12-12)
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1): $*"
echo "git $(git -C "$HOME/SAC-SAR-SSL" rev-parse --short HEAD)"
"$PYTHON" -u "$HOME/SAC-SAR-SSL/scripts/realman/embed_probe.py" "$TAR" "$OUT" "$@"
if [[ " $* " != *" --smoke "* ]]; then
	"$PYTHON" -u "$HOME/SAC-SAR-SSL/scripts/realman/probe_tdoa.py" "$TAR" "$OUT" "$OUT/probe_results.json"
fi
echo "$(date) done"
