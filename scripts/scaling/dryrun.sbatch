#!/bin/bash
#SBATCH --job-name=scale_dry
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,282,283,284,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Data-scaling dry run (Yotam 12-08 23:25; decisions b005523): ipd16_{sac,nosac}_{d25,d50} launch args, 40 steps each, + a
# 20-step 1x replay (today's code, trainer defaults). Config diff vs ipd16_sac / ipd16_nosac: only train_subset, nepoch,
# lr_patience may differ. Also: subsets nested + sizes, train size, steps/epoch and total steps, stats recomputed on the
# subset with the 1x procedure (replay reproduces ipd16_sac's stats exactly), subset vs 1x stat shifts. Prints [dry run] PASS/FAIL.
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$HOME/sac-ssamba/env.sh"
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src
X=/scratch200/yotams2/SAC-SAR-SSL
TAR=$X/data/MicSig/simu_pretrain.tar
SUB=$X/data/MicSig/subsets_1x
OUT=$X/exp/_smoke_scale
rm -rf "$OUT"; mkdir -p "$OUT"
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "git $(git -C "$REPO_ROOT" rev-parse --short HEAD)$(git -C "$REPO_ROOT" diff --quiet || echo -dirty)"
source "$REPO_ROOT/scripts/scaling/args.sh"
cd "$REPO_ROOT/code"
SMOKE=(--num-val 512 --num-workers 5)
"$PYTHON" -u ssamba_spatial_pretrain.py --tar "$TAR" --exp-dir "$OUT/replay" --sac-lambda 0.02 --max-steps 20 "${SMOKE[@]}"
for a in sac_d25 nosac_d25 sac_d50 nosac_d50; do
	v=ARGS_${a^^}; eval "args=(\"\${$v[@]}\")"
	echo "===== $a: ${args[*]}"
	"$PYTHON" -u ssamba_spatial_pretrain.py --tar "$TAR" --exp-dir "$OUT/$a" "${args[@]}" --max-steps 40 "${SMOKE[@]}"
done
"$PYTHON" -u "$REPO_ROOT/scripts/scaling/dry_check.py" "$X/exp/ssamba_pretrain" "$OUT" "$SUB"
for a in replay sac_d25 nosac_d25 sac_d50 nosac_d50; do echo "== $a"; grep -m1 '"step": 20,' "$OUT/$a/log.jsonl" | cut -c1-240; done
echo "$(date) done"
