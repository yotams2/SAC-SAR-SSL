#!/bin/bash
#SBATCH --job-name=pinna_probes
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --nice=100
#SBATCH --open-mode=append
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# PinnaNet headroom test (Yotam 12-07 16:25, pre-registered 16:40) part (1): frozen spatial probes, label `pinnanet`,
# EXACTLY the gramt_bf_r1129 protocol (scripts/gramt_spatial_eval.sbatch: lineareval, R8, 20 ep, lr 1e-3 / 1e-4, best by
# val) with --gramt-model labhamlet/PinnaNet (code/gramt_spatial.py -> gramt_wrapper.PinnaNetEncoder, same readout).
# Disk: tasks run SERIALLY and each task's *.tar (full-model copies of a frozen public encoder + head, ~2.5 GB/task,
# regenerable) are deleted once its test JSON exists, so the peak stays ~2.5 GB (62 GB free at launch; segSAC first).
set -uo pipefail
cd ~/SAC-SAR-SSL
EXP=/scratch200/yotams2/SAC-SAR-SSL/exp
for T in ${TASKS:-TDOA T60 DRR C50 ABS}; do
	bash scripts/gramt_spatial_eval.sbatch pinnanet "$T" lineareval --gramt-model labhamlet/PinnaNet
	R=$EXP/$T/pinnanet/downstream_test_res_lineareval.json
	if [ -s "$R" ]; then
		du -sch $EXP/$T/pinnanet/*/*.tar 2>/dev/null | tail -1; rm -f $EXP/$T/pinnanet/*/*.tar; echo "[disk] $T tars removed"
	else
		echo "[disk] $T: no test result, tars kept"
	fi
done
echo "$(date) probes done"
