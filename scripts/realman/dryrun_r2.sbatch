#!/bin/bash
#SBATCH --job-name=rm_dry2
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,282,283,284,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# dry run of the nosac_rm rerun (12-11): 40 steps + config diff, then a forced guard firing (factor 0.5) that must stop the trainer
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$HOME/sac-ssamba/env.sh"
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src
X=/scratch200/yotams2/SAC-SAR-SSL; OUT=$X/exp/_dry_rm_r2
rm -rf "$OUT"; mkdir -p "$OUT"
echo "git $(git -C "$REPO_ROOT" rev-parse --short HEAD)$(git -C "$REPO_ROOT" diff --quiet || echo -dirty)"
source "$REPO_ROOT/scripts/realman/args.sh"
cd "$REPO_ROOT/code"
run() { "$PYTHON" -u ssamba_spatial_pretrain.py --tar "$RM_TAR" --exp-dir "$1" "${@:2}" --max-steps 40 --num-val 512 --num-workers 5; }
run "$OUT/nosac_rm_r2" "${ARGS_NOSAC_RM_R2[@]}"
rc=0; run "$OUT/guardtest" --loss-guard 0.5 || rc=$?
[ "$rc" -ne 0 ] && [ -f "$OUT/guardtest/GUARD_FIRED.json" ] || { echo "guard test FAILED (rc $rc)"; exit 1; }
echo "[guard test] fired as intended, exit $rc"; cut -c1-200 "$OUT/guardtest/GUARD_FIRED.json" | head -5
"$PYTHON" -u "$REPO_ROOT/scripts/realman/dry_check.py" "$X/exp/ssamba_pretrain" "$OUT" "$RM_TAR" nosac_rm_r2
echo "$(date) done"
