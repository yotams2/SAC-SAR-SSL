#!/bin/bash
#SBATCH --job-name=s2_dry
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out

# Stage-2 dry run (2026-11-30, before any stage-2 launch): front-end / frozen-path checks (_stage2_check.py), then
# 40 steps of S2a (the launch config, HSIC off), 40 steps with HSIC on (weight 1, exercises the term and its gradient),
# and 20 steps with the spatial input unmasked (--spat-mask-cols 0: the copy-the-target shortcut). Grad shares at every
# logged step. Exp dirs under exp/_smoke_stage2 (deleted after reading). Usage: sbatch scripts/stage2_dryrun.sbatch
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$HOME/sac-ssamba/env.sh"
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src
TAR=/scratch200/yotams2/SAC-SAR-SSL/data/MicSig/simu_pretrain.tar
SPAT=/scratch200/yotams2/SAC-SAR-SSL/exp/ssamba_pretrain/ipd16_sac/encoder_final.pth
OUT=/scratch200/yotams2/SAC-SAR-SSL/exp/_smoke_stage2
rm -rf "$OUT"; mkdir -p "$OUT"
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "git $(git -C "$REPO_ROOT" rev-parse --short HEAD)$(git -C "$REPO_ROOT" diff --quiet || echo -dirty)"
cd "$REPO_ROOT/code"
"$PYTHON" -u _stage2_check.py --tar "$TAR" --spat-ckpt "$SPAT"
COMMON=(--tar "$TAR" --spat-ckpt "$SPAT" --num-val 512 --log-every 10 --grad-share-every 10 --grad-share-window 0 40
	--snapshot-epochs --num-workers 5)
echo "===== S2a config, 40 steps"
"$PYTHON" -u stage2_pretrain.py "${COMMON[@]}" --exp-dir "$OUT/s2a" --max-steps 40
echo "===== HSIC on (weight 1), 40 steps"
"$PYTHON" -u stage2_pretrain.py "${COMMON[@]}" --exp-dir "$OUT/hsic1" --max-steps 40 --hsic-lambda 1.0
echo "===== spatial input unmasked, loss on all columns, 20 steps"
"$PYTHON" -u stage2_pretrain.py "${COMMON[@]}" --exp-dir "$OUT/unmasked" --max-steps 20 --spat-mask-cols 0 --dec-loss-cols all
echo "$(date) done"
