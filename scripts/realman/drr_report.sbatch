#!/bin/bash
#SBATCH --job-name=rm_drrrep
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --constraint=ib_dj
#SBATCH --exclude=compute-0-[284,348,356]
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# DRR report (night plan 12-12): after the staging array (afterany). Aggregate + checks, then probe_ci over all embeddings (incl. DRR).
set -uo pipefail
cd ~/SAC-SAR-SSL; source ~/sac-ssamba/env.sh; source scripts/realman/status_alert.sh
X=/scratch200/yotams2/SAC-SAR-SSL; D=/scratch200/yotams2/realman/drr; P=$X/exp/realman_probe
"$PYTHON" -u scripts/realman/drr_aggregate.py $D $X/data/MicSig/realman_probe.tar.meta.jsonl /scratch200/yotams2/realman_feas/info/dataset_info_scene_info.json $D/drr_checks.json > $D/drr_checks.txt 2>&1 \
	|| { status_alert "DRR aggregate FAILED; see $D/drr_checks.txt**"; exit 1; }
cat $D/drr_checks.txt
M=$("$PYTHON" -c "import json; r=json.load(open('$D/drr_checks.json')); print(len(r['missing_tasks']), round(r['t60']['spearman'],2), round(r['noise']['drr_bias_db_p50_p95'][0],2))")
"$PYTHON" -u scripts/realman/probe_ci.py $X/data/MicSig/realman_probe.tar $P $P/probe_ci.json > $P/probe_ci.txt 2>&1 || { status_alert "DRR probe (probe_ci) FAILED; see $P/probe_ci.txt**"; exit 1; }
cat $P/probe_ci.txt
B=$(sed -n '/^== drr/,/^\[rule\]/p' $P/probe_ci.txt | sed -n 2,4p | tr -s ' ' | tr '\n' ';')
status_alert "DRR done (report-only): missing tasks / T60 Spearman / median noise bias dB = $M; best DRR probes: $B full: $D/drr_checks.txt, $P/probe_ci.txt**"
