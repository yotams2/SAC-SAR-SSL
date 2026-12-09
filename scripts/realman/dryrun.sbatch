#!/bin/bash
#SBATCH --job-name=rm_dry
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,282,283,284,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# RealMAN pilot Step 1 dry run (decisions 2026-12-09 08:08): the 3 arms' launch args (scripts/realman/args.sh) on the
# rendered RealMAN tar, 40 steps each; config diff vs ipd16_sac_2x + steps/epoch + stats (scripts/realman/dry_check.py).
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$HOME/sac-ssamba/env.sh"
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src
X=/scratch200/yotams2/SAC-SAR-SSL
OUT=$X/exp/_dry_rm
rm -rf "$OUT"; mkdir -p "$OUT"
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "git $(git -C "$REPO_ROOT" rev-parse --short HEAD)$(git -C "$REPO_ROOT" diff --quiet || echo -dirty)"
source "$REPO_ROOT/scripts/realman/args.sh"
cd "$REPO_ROOT/code"
for a in nosac_rm sac_rm sac_sim2rm; do
	v=ARGS_${a^^}; eval "args=(\"\${$v[@]}\")"
	echo "===== $a: ${args[*]}"
	"$PYTHON" -u ssamba_spatial_pretrain.py --tar "$RM_TAR" --exp-dir "$OUT/$a" "${args[@]}" --max-steps 40 --num-val 512 --num-workers 5
done
# SAC gradient share (Yotam 12-09 ~17:15; λ 0.02 was COPIED from ipd16_sac_2x, not recomputed): logged every 5 steps over 40
# steps for sac_rm, sac_sim2rm, and the sim reference = ipd16_sac config on the 1x sim tar (sac_2x's own ls2x half is archived).
for a in sac_rm sac_sim2rm; do
	v=ARGS_${a^^}; eval "args=(\"\${$v[@]}\")"
	echo "===== gs_$a: ${args[*]} --grad-share-every 5"
	"$PYTHON" -u ssamba_spatial_pretrain.py --tar "$RM_TAR" --exp-dir "$OUT/gs_$a" "${args[@]}" --grad-share-every 5 --max-steps 40 --num-val 512 --num-workers 5 | grep -E '^\{"step": [0-9]+, "gs_|^\[stats\]|^\[init\]' || echo "[gradshare] gs_$a FAILED (non-fatal)"
done
echo "===== gs_sim_sac1x: --sac-lambda 0.02 --grad-share-every 5 (sim 1x tar)"
"$PYTHON" -u ssamba_spatial_pretrain.py --tar "$X/data/MicSig/simu_pretrain.tar" --exp-dir "$OUT/gs_sim_sac1x" --sac-lambda 0.02 --grad-share-every 5 --max-steps 40 --num-val 512 --num-workers 5 | grep -E '^\{"step": [0-9]+, "gs_' || echo "[gradshare] gs_sim_sac1x FAILED (non-fatal)"
"$PYTHON" -u "$REPO_ROOT/scripts/realman/dry_check.py" "$X/exp/ssamba_pretrain" "$OUT" "$RM_TAR"
echo "$(date) done"
