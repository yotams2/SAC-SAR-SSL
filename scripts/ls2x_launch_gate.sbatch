#!/bin/bash
#SBATCH --job-name=ls2x_gate
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=0:15:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# 2x auto-launch (Yotam 12-02 23:20: approved after BOTH checks pass). Runs after render_2x -> geom_2x + ls2x_dry
# (afterok); launches ipd16_{sac,nosac}_2x ONLY if the geometry log says PASS and the dry-run log says PASS.
# argv: geom log, dry-run log. Run from the SAC-SAR-SSL root.
set -euo pipefail
G=$1; D=$2
echo "$(date) gate: $G / $D"
grep -q "GEOMETRY CHECK PASS" "$G" || { echo "geometry check did not PASS: not launching"; grep "GEOMETRY CHECK" "$G" || true; exit 1; }
grep -q "^\[dry run\] PASS" "$D" || { echo "dry run did not PASS: not launching"; grep "\[dry run\]\|NOT allowed" "$D" || true; exit 1; }
echo "both PASS: launching"
cd "${SLURM_SUBMIT_DIR:-$HOME/SAC-SAR-SSL}"
bash scripts/launch_ls2x.sh
