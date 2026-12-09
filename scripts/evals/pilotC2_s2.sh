#!/bin/bash
# Pilot C2 seed 2 (agreed 2026-11-22): C2 seed 1's config, --seed 2. Pilot C's eval set + check 4a on joint_final.
set -euo pipefail
J=${JOINT_EXP:-/scratch200/yotams2/SAC-SAR-SSL/exp/joint_pretrain}
D=$J/pilotC2_ctr_s2
sbatch --parsable scripts/swap_shufdiag.sbatch /scratch200/yotams2/SAC-SAR-SSL/exp/shufdiag/pilotC2_s2.json \
	C2s2_final=$D:joint_final.pth
# Ridge concat check (11-23): dump C2 s2 embeddings, then ridge over all 6 models -> exp/ridge/ridge_6.json
R=/scratch200/yotams2/SAC-SAR-SSL/exp/ridge
rd=$(sbatch --parsable --job-name=ridge_dump_C2s2 scripts/ridge_dump.sbatch $D/spec_encoder_final.pth $D/spat_encoder_final.pth $R/C2s2.npz)
sbatch --parsable --dependency=afterok:$rd scripts/ridge_probe.sbatch $R/ridge_6.json A=$R/A.npz C=$R/C.npz Cs2=$R/Cs2.npz Csac=$R/Csac.npz C2=$R/C2.npz C2s2=$R/C2s2.npz
PC_RUN=pilotC2_ctr_s2 PC_LABEL=jointC2s2 exec bash scripts/evals/pilotC.sh
