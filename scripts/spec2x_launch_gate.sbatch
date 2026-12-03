#!/bin/bash
#SBATCH --job-name=spec2x_gate
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=0:15:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Spectral 2x launch gate (Yotam 12-03 12:45): runs after both dry runs + the unpaired8 archive (afterok); launches
# specobj_{c2,c4}_2x ONLY if both dry-run logs end in "[dry run] PASS" (launch_spec2x.sh then applies the disk guard).
# argv: dry-run log C2_2X, dry-run log C4_2X. Run from the SAC-SAR-SSL root.
set -euo pipefail
echo "$(date) gate: $*"
for D in "$@"; do grep -q "\[dry run\] PASS" "$D" || { echo "dry run did not PASS ($D): not launching"; grep "FAIL\|NOT ALLOWED" "$D" || true; exit 1; }; done
echo "both PASS: launching"
cd "${SLURM_SUBMIT_DIR:-$HOME/SAC-SAR-SSL}"
bash scripts/launch_spec2x.sh
