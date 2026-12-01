#!/bin/bash
#SBATCH --job-name=specobj_dry
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# RQ3 C1 / C2 dry run (2026-12-01): checks (_specobj_check.py), then 40 steps of each arm with the EXACT launch args
# (+ --max-steps 40 --num-val 512 --log-every 10), then the config diff vs specmono10 (_specobj_argdiff.py).
# Any failure exits non-zero, so the afterok training jobs never start. Smoke dirs deleted at the end.
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$HOME/sac-ssamba/env.sh"
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src
X=/scratch200/yotams2/SAC-SAR-SSL
TAR=$X/data/MicSig/simu_pretrain.tar LAB=$X/exp/hubert_labels OUT=$X/exp/_smoke_specobj
rm -rf "$OUT"; mkdir -p "$OUT"
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
cd "$REPO_ROOT/code"
"$PYTHON" -u _specobj_check.py "$TAR" "$LAB"
source "$REPO_ROOT/scripts/specobj_args.sh"
for arm in c1 c2; do
	eval "A=(\"\${ARGS_${arm^^}[@]}\")"
	echo "===== $arm: ${A[*]} (40 steps)"
	"$PYTHON" -u spec_objective_pretrain.py --tar "$TAR" --exp-dir "$OUT/$arm" "${A[@]}" --max-steps 40 --num-val 512 --log-every 10
	"$PYTHON" -u _specobj_argdiff.py "$OUT/$arm/args.json"
done
rm -rf "$OUT"
echo "$(date) DRY RUN PASS"
