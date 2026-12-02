#!/bin/bash
#SBATCH --job-name=r2_diag
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,282,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Yotam 2026-12-02 13:55 §2: ridge R² of WavLM L13 from the encoder (segment + clip level), code/r2_wavlm_diag.py.
# Usage, from the SAC-SAR-SSL root: sbatch scripts/r2_wavlm_diag.sbatch <out.jsonl> label=ckpt [label=ckpt ...]
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$HOME/sac-ssamba/env.sh"
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src
OUT=$1; shift
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) git $(git -C "$REPO_ROOT" rev-parse --short HEAD)"
cd "$REPO_ROOT/code"
A=(); for c in "$@"; do A+=(--ckpt "$c"); done
"$PYTHON" -u r2_wavlm_diag.py --out "$OUT" "${A[@]}"
echo "$(date) done"
