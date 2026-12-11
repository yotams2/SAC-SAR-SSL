#!/bin/bash
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,282,283,284,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Clipped-pair dry run (decisions 12-12): ARM = nosac_rm | sac_rm, 500 steps, NO clipping, grad norm every step; run dir node-local,
# small files copied to /scratch200/.../exp/_dry_rm_clip/<arm>_clip. nosac arm also: 30-step forced-clipping test (C = 1e-3).
set -euo pipefail
ARM=$1
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$HOME/sac-ssamba/env.sh"; export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src
X=/scratch200/yotams2/SAC-SAR-SSL; OUT=$X/exp/_dry_rm_clip; mkdir -p "$OUT"
L=${TMPDIR:-/tmp}/dryclip_${SLURM_JOB_ID}; mkdir -p "$L"; trap 'rm -rf "$L"' EXIT
case "$(realpath "$L")" in /scratch200*) echo "local dir on /scratch200"; exit 1;; esac
echo "$(date) $(hostname) job $SLURM_JOB_ID $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1): $ARM"
echo "git $(git -C "$REPO_ROOT" rev-parse --short HEAD)$(git -C "$REPO_ROOT" diff --quiet || echo -dirty)"
source "$REPO_ROOT/scripts/realman/args.sh"
v=ARGS_${ARM^^}; eval "args=(\"\${$v[@]}\")"
cd "$REPO_ROOT/code"
run() { local d=$1; shift; "$PYTHON" -u ssamba_spatial_pretrain.py --tar "$RM_TAR" --exp-dir "$d" "$@" --num-val 512 --num-workers 5; }
run "$L/${ARM}_clip" "${args[@]}" "${CLIP_EXTRA[@]}" --max-steps 500
mkdir -p "$OUT/${ARM}_clip"; cp "$L/${ARM}_clip"/{args.json,log.jsonl,norm_stats.json,grad_norm.jsonl} "$OUT/${ARM}_clip/"
if [ "$ARM" = nosac_rm ]; then
	run "$L/cliptest" "${args[@]}" "${CLIP_EXTRA[@]}" --clip-grad-norm 1e-3 --max-steps 30
	mkdir -p "$OUT/cliptest"; cp "$L/cliptest"/{args.json,log.jsonl,grad_norm.jsonl} "$OUT/cliptest/"
fi
echo "$(date) done"
