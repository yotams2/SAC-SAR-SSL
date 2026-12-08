#!/bin/bash
#SBATCH --job-name=scale_drycheck
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --exclude=compute-0-392
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Re-run ONLY the data-scaling dry-run checks (fixed cue-key condition, 12-09 00:10) on the outputs of dry run 24001364
# (exp/_smoke_scale: 1x replay + 4 arms x 40 steps; nothing retrained). CPU.
set -euo pipefail
X=/scratch200/yotams2/SAC-SAR-SSL
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} git $(git -C "$SLURM_SUBMIT_DIR" rev-parse --short HEAD)"
cd "$SLURM_SUBMIT_DIR/code"
/scratch200/yotams2/venvs/sac/bin/python -u ../scripts/scaling/dry_check.py $X/exp/ssamba_pretrain $X/exp/_smoke_scale $X/data/MicSig/subsets_1x
echo "$(date) done"
