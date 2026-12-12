#!/bin/bash
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --constraint=ib_dj
#SBATCH --exclude=compute-0-[284,348,356]
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
set -uo pipefail
cd ~/SAC-SAR-SSL; source ~/sac-ssamba/env.sh; source scripts/realman/status_alert.sh
X=/scratch200/yotams2/SAC-SAR-SSL; O=$EMB
n=$(ls $O/*.npz 2>/dev/null | grep -v smoke | wc -l); [ "$n" -ge 2 ] || { status_alert "EXPLORATORY epoch-10: embeddings missing ($n of 3)**"; exit 1; }
"$PYTHON" -u scripts/realman/probe_ci.py $X/data/MicSig/realman_probe.tar $O $O/probe_ci.json EXPLOR_ep10_sac_vs_nosac_r2=ipd16_sac_rm_ep10/ipd16_nosac_rm_r2_ep10 EXPLOR_ep10_sac_vs_nosac_orig=ipd16_sac_rm_ep10/ipd16_nosac_rm_ep10 ${EXTRA:-} > $O/probe_ci.txt 2>&1 \
	|| { status_alert "EXPLORATORY epoch-10 probe FAILED; see $O/probe_ci.txt**"; exit 1; }
cat $O/probe_ci.txt
status_alert "EXPLORATORY epoch-10 done: $(grep -E '^\[rule\] EXPLOR' $O/probe_ci.txt | cut -d';' -f1 | tr '\n' ';') full: $O/probe_ci.txt**"
