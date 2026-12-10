#!/bin/bash
#SBATCH --job-name=rm_rungate
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --constraint=ib_dj
#SBATCH --exclude=compute-0-284
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# RealMAN gate for the 3 GPU runs (Yotam 12-09 ~17:08; rules decisions 12:19): exits 1 (-> afterok runs never start) if
# CUE UNUSABLE or SCENE-DOMINATED fired in cue_diagnostics.json, or if the dry run did not print "[dry run] PASS".
# usage: sbatch --dependency=afterok:<diag>:<dryrun> gate_runs.sbatch <diag json> <dry-run log>
set -euo pipefail
source "$HOME/sac-ssamba/env.sh"
J=$1; DRY=$2
echo "$(date) gate: $J, $DRY"
"$PYTHON" - "$J" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))['rules']
print('rules', r)
sys.exit(1 if (r['cue_unusable'] or r['scene_dominated']) else 0)
PY
grep -q '^\[dry run\] PASS' "$DRY" || { echo "GATE FAIL: dry run did not PASS"; exit 1; }
source "$HOME/SAC-SAR-SSL/scripts/space_guard.sh"; space_guard 60 || { echo "GATE FAIL: < 60 GB free on /scratch200"; exit 1; }  # 12-10: disk check before the runs start
echo "$(date) GATE PASS"
