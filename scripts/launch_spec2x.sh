#!/bin/bash
# Spectral 2x launch (Yotam 12-03 12:45): specobj_c2_2x + specobj_c4_2x (seed 1), normal priority, + eval gates
# (scripts/evals/specobj.sh: SC2 / SID / ER, leakage TDOA / T60 / DRR, attention probe; nice 100). Run from the SAC-SAR-SSL root.
set -euo pipefail
source scripts/space_guard.sh; source scripts/specobj_args.sh
X=/scratch200/yotams2/SAC-SAR-SSL
export EXCLUDE=compute-0-[18,53,58,282,291,300,376,419,420] TRAINER=spec_objective_pretrain.py PAIRED_TAR=$X/data/MicSig/simu_pretrain.tar
for ARM in C2_2X C4_2X; do RUN=specobj_${ARM,,}; [ ! -e "$X/exp/joint_pretrain/$RUN" ] || { echo "$RUN exists: refusing"; exit 1; }; done
space_guard
for ARM in C2_2X C4_2X; do
	RUN=specobj_${ARM,,}; eval "A=(\"\${ARGS_${ARM}[@]}\")"
	a=$(sbatch --parsable --exclude="$EXCLUDE" --job-name=$RUN scripts/swap_pretrain.sbatch $RUN "${A[@]}")
	g=$(SPECOBJ_RUN=$RUN sbatch --parsable --export=ALL --dependency=afterany:$a scripts/pretrain_gate.sbatch $X/exp/joint_pretrain/$RUN $a scripts/evals/specobj.sh)
	echo "$RUN: piece $a, eval gate $g"
done
