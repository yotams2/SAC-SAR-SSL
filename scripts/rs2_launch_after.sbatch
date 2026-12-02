#!/bin/bash
#SBATCH --job-name=rs2_launch
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# 2026-12-02 (Yotam D3): launch rs2ft_raw once its dry run passed (afterok) and the B = 0 sanity probes ended (afterany).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
VARIANT=raw HSIC="--hsic-layers 5,13" bash scripts/launch_rs2.sh
