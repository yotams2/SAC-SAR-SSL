#!/bin/bash
#SBATCH --job-name=dump_mfcc
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# C3 targets (RQ3, 2026-12-02): code/dump_mfcc.py -> exp/mfcc_frames/mfcc_{pretrain,preval}.npy (fp16, ~1.7 GB).
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$HOME/sac-ssamba/env.sh"
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src
X=/scratch200/yotams2/SAC-SAR-SSL
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local}"
cd "$REPO_ROOT/code"
"$PYTHON" -u dump_mfcc.py --tar $X/data/MicSig/simu_pretrain.tar --out-dir $X/exp/mfcc_frames --num-workers 6
echo "$(date) done"
