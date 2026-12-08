#!/bin/bash
#SBATCH --job-name=scale_gate
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --exclude=compute-0-392
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=0:15:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Data-scaling auto-launch (Yotam 12-08 23:25; decisions b005523): after select_subsets + scaling/dryrun (afterok);
# launches the 4 runs ONLY if the selection log and the dry-run log both say PASS (launch.sh applies the 60 GB guard).
# argv: selection log, dry-run log. Run from the SAC-SAR-SSL root.
set -euo pipefail
S=$1; D=$2
echo "$(date) gate: $S / $D"
grep -q "^\[select\] PASS" "$S" || { echo "selection did not PASS: not launching"; exit 1; }
grep -q "^\[dry run\] PASS" "$D" || { echo "dry run did not PASS: not launching"; grep "\[dry run\]\|NOT allowed\|\[steps\]" "$D" || true; exit 1; }
echo "both PASS: launching"
cd "${SLURM_SUBMIT_DIR:-$HOME/SAC-SAR-SSL}"
bash scripts/scaling/launch.sh
