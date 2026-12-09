#!/bin/bash
#SBATCH --job-name=sc2s2_gate
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --exclude=compute-0-392
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=0:15:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Seed-2 auto-launch (Yotam 12-09; decisions 012b9b0). argv: ARM (clip | c4), dry-run log. Launches the run + the standard
# specobj eval gate (nice 100) ONLY if the dry run PASSED and >= 60 GB are free. (SBATCH_EXCLUDE is NOT read by slurm 26.05:
# the eval jobs exclude compute-0-284 via their own #SBATCH --exclude lines, added 12-09 09:10.)
set -euo pipefail
ARM=$1; D=$2
echo "$(date) gate $ARM: $D"
grep -q "^\[dry run\] PASS" "$D" || { echo "dry run did not PASS: not launching"; grep "\[dry\|NOT ALLOWED\|args_diff" "$D" || true; exit 1; }
cd "${SLURM_SUBMIT_DIR:-$HOME/SAC-SAR-SSL}"
source scripts/space_guard.sh; source scripts/specobj_args.sh
X=/scratch200/yotams2/SAC-SAR-SSL
case $ARM in clip) RUN=specobj_clipsc2_s2; A=("${ARGS_CLIPSC2_S2[@]}");; c4) RUN=specobj_c4sc2_s2; A=("${ARGS_C4SC2_S2[@]}");; esac
export SBATCH_EXCLUDE=$EXCL_S2 EXCLUDE=$EXCL_S2 TRAINER=spec_objective_pretrain.py PAIRED_TAR=$SC2TAR
[ ! -e "$X/exp/joint_pretrain/$RUN" ] || { echo "$RUN exists: refusing"; exit 1; }
space_guard
a=$(sbatch --parsable --exclude="$EXCL_S2" --job-name=$RUN scripts/swap_pretrain.sbatch $RUN "${A[@]}")
g=$(SPECOBJ_RUN=$RUN sbatch --parsable --export=ALL --dependency=afterany:$a scripts/pretrain_gate.sbatch $X/exp/joint_pretrain/$RUN $a scripts/evals/specobj.sh)
echo "$RUN: piece $a, eval gate $g (SBATCH_EXCLUDE=$SBATCH_EXCLUDE)"
