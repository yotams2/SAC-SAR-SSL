#!/bin/bash
#SBATCH --job-name=c4p_launch
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# C4p launch (2026-12-02), after a passed dry run: training with lambda_c from exp/_c4p_clip_sac_rule.json + eval gate.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source scripts/space_guard.sh; source scripts/specobj_args.sh
X=/scratch200/yotams2/SAC-SAR-SSL; RUN=specobj_c4p
[ ! -e "$X/exp/joint_pretrain/$RUN" ] || { echo "$RUN exists: refusing"; exit 1; }
LAM=$(python3 -c "import json;print(json.load(open('$X/exp/_c4p_clip_sac_rule.json'))['lambda'])")
export EXCLUDE=compute-0-[18,53,58,282,291,300,376,419,420] TRAINER=spec_objective_pretrain.py PAIRED_TAR=$X/data/MicSig/simu_pretrain.tar
space_guard
a=$(sbatch --parsable --exclude="$EXCLUDE" --job-name=$RUN scripts/swap_pretrain.sbatch $RUN "${ARGS_C4P[@]}" --clip-sac-lambda "$LAM")
g=$(SPECOBJ_RUN=$RUN sbatch --parsable --export=ALL --dependency=afterany:$a scripts/pretrain_gate.sbatch $X/exp/joint_pretrain/$RUN $a scripts/evals/specobj.sh)
echo "$RUN: lambda_c $LAM, piece $a, eval gate $g"
