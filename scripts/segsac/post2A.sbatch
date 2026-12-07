#!/bin/bash
#SBATCH --job-name=segsac_post
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --exclude=compute-0-392
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=23:00:00
#SBATCH --nice=100
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# segSAC (Yotam 12-07 14:16; decisions d1959dd): after Phase 2A run specobj_segsac_<r>'s evals, rerun the Phase 0 headroom
# controls on its checkpoint (context only). Waits until <exp>/.done exists, the gate has submitted the probe (probe jsonl
# exists) and no queued / running job name contains "segsac_<r>_" (probe, leakage, attn), then submits tok_gpu.sbatch
# (GPU, nice 100) -> ctrl.sbatch controls.py (CPU, afterok). arg: r tag (r1 | r025 | r25)
set -uo pipefail
R=$1; RUN=specobj_segsac_$R; EXP=/scratch200/yotams2/SAC-SAR-SSL/exp/joint_pretrain/$RUN
PJ=/scratch200/yotams2/sac-ssamba/exp/_probes/specobjsegsac_${R}_spec_probe.jsonl
echo "$(date) $(hostname) job $SLURM_JOB_ID: waiting for $RUN evals"
while true; do
	busy=$(squeue -u yotams2 -h -o '%j' | grep -c "segsac_${R}_")
	if [ -f "$EXP/.done" ] && [ -s "$PJ" ] && [ "$busy" -eq 0 ]; then break; fi
	sleep 300
done
echo "$(date) evals of $RUN finished; submitting controls"
cd ~/SAC-SAR-SSL/scripts/segsac
t=$(sbatch --parsable tok_gpu.sbatch segsac_$R)
c=$(sbatch --parsable --dependency=afterok:$t ctrl.sbatch controls.py segsac_$R)
echo "tokens $t controls $c"
