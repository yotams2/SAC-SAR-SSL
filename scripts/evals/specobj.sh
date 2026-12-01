#!/bin/bash
# RQ3 objective arms (2026-12-01): SPECOBJ_RUN=specobj_c1|specobj_c2. Same evals as specmono10 (stage2.sh: speech probes
# SC2 / SID / ER, current readout, + leakage on TDOA / T60 / DRR; nice 100) + the one-query attention probe.
set -euo pipefail
RUN=$SPECOBJ_RUN
S2_RUN=$RUN S2_LABEL=${RUN/_/} bash scripts/evals/stage2.sh
J=/scratch200/yotams2/SAC-SAR-SSL/exp/joint_pretrain
(cd ~/sac-ssamba && sbatch --parsable --nice=${NICE:-100} --job-name=${RUN}_attn scripts/diag/spec_attn_probe.sbatch \
	/scratch200/yotams2/sac-ssamba/exp/_probes/${RUN}_attn_probe.jsonl stage2:$J/$RUN/spec_encoder_final.pth)
