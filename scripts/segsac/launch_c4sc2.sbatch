#!/bin/bash
#SBATCH --job-name=c4sc2_gate
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --exclude=compute-0-392
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=0:15:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# c4sc2 auto-launch (Yotam 12-08 23:25; decisions b005523): after dryrun_c4sc2 (afterok); launches specobj_c4sc2 + the
# standard specobj eval gate (nice 100) ONLY if the dry-run log says PASS and >= 60 GB are free. argv: dry-run log.
set -euo pipefail
D=$1
echo "$(date) gate: $D"
grep -q "^\[dry run\] PASS" "$D" || { echo "dry run did not PASS: not launching"; grep "\[dry\|NOT ALLOWED\|args_diff" "$D" || true; exit 1; }
cd "${SLURM_SUBMIT_DIR:-$HOME/SAC-SAR-SSL}"
source scripts/space_guard.sh; source scripts/specobj_args.sh
X=/scratch200/yotams2/SAC-SAR-SSL; RUN=specobj_c4sc2
export EXCLUDE=compute-0-[18,53,58,282,291,300,376,419,420] TRAINER=spec_objective_pretrain.py PAIRED_TAR=$SC2TAR
[ ! -e "$X/exp/joint_pretrain/$RUN" ] || { echo "$RUN exists: refusing"; exit 1; }
space_guard
a=$(sbatch --parsable --exclude="$EXCLUDE" --job-name=$RUN scripts/swap_pretrain.sbatch $RUN "${ARGS_C4SC2[@]}")
g=$(SPECOBJ_RUN=$RUN sbatch --parsable --export=ALL --dependency=afterany:$a scripts/pretrain_gate.sbatch $X/exp/joint_pretrain/$RUN $a scripts/evals/specobj.sh)
echo "$RUN: piece $a, eval gate $g"
