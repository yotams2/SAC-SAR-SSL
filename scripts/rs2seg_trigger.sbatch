#!/bin/bash
#SBATCH --job-name=rs2seg_trigger
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:15:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Yotam 2026-12-02 12:45: after rs2ft_raw's final-encoder speech probe (and a passed rs2seg dry run, via afterok):
# SC2 linear > 11.3 (rs2's GO clause fails) -> launch rs2seg or rs2segW (branch file); SC2 <= 11.3 -> do not launch (Yotam decides).
# Usage, from the SAC-SAR-SSL root: sbatch --dependency=afterok:<probe>:<dryrun> scripts/rs2seg_trigger.sbatch <probe jsonl>
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
J=$1
SC2=$(python3 -c "
import json, sys
r = [json.loads(l) for l in open('$J') if 'rs2ft_raw/encoder_final.pth' in l]
assert len(r) == 1, len(r); print(round(100 * r[0]['sc2/linear_acc'], 2))")
SID=$(python3 -c "
import json; r = [json.loads(l) for l in open('$J') if 'rs2ft_raw/encoder_final.pth' in l][0]; print(round(100 * r['sid/linear_acc'], 2))")
echo "$(date) rs2ft_raw final: SC2 linear $SC2, SID linear $SID"
if python3 -c "import sys; sys.exit(0 if $SC2 > 11.3 else 1)"; then
	echo "SC2 $SC2 > 11.3: GO clause fails -> launching rs2seg"
	bash scripts/launch_rs2seg.sh
	echo "LAUNCHED" > /scratch200/yotams2/SAC-SAR-SSL/exp/ssamba_pretrain/_rs2seg_trigger.txt
else
	echo "SC2 $SC2 <= 11.3: NOT launching rs2seg; ping Yotam"
	echo "NOT LAUNCHED (SC2 $SC2)" > /scratch200/yotams2/SAC-SAR-SSL/exp/ssamba_pretrain/_rs2seg_trigger.txt
fi
