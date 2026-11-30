#!/bin/bash
#SBATCH --job-name=s2_heldout
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out

# Held-out CKA + decoder-shuffle test of both stage-2 arms (code/stage2_heldout.py; 2,000 pretest clips) ->
# results/analysis/unprivileged/stage2_heldout.json (results worktree). Waits (up to 4 h) for both runs' .done.
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$HOME/sac-ssamba/env.sh"
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src
X=/scratch200/yotams2/SAC-SAR-SSL
for i in $(seq 1 240); do [ -f $X/exp/joint_pretrain/stage2_s2a/.done ] && [ -f $X/exp/joint_pretrain/stage2_s2b/.done ] && break; sleep 60; done
OUT=$HOME/SAC-SAR-SSL-results/results/analysis/unprivileged/stage2_heldout.json
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) -> $OUT"
cd "$REPO_ROOT/code"
"$PYTHON" -u stage2_heldout.py --tar $X/data/MicSig/simu_pretrain.tar --out "$OUT" \
	--runs S2a=$X/exp/joint_pretrain/stage2_s2a S2b=$X/exp/joint_pretrain/stage2_s2b
echo "$(date) done"
