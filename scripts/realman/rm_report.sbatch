#!/bin/bash
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --constraint=ib_dj
#SBATCH --exclude=compute-0-[284,348,356]
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# RealMAN report after an embedding job (night plan 12-12): probe_ci over all embeddings (TDOA rules + CIs, distance, DRR if labels
# exist), clip fraction of LABEL's run, one-line summary at the top of STATUS.md. usage: rm_report.sbatch LABEL EMBED_JOB_ID
set -uo pipefail
cd ~/SAC-SAR-SSL; source ~/sac-ssamba/env.sh; source scripts/realman/status_alert.sh
l=$1; X=/scratch200/yotams2/SAC-SAR-SSL; D=$X/exp/realman_probe
[ -f "$D/$l.npz" ] || { status_alert "RealMAN report: no embedding for $l (embed job $2 failed?)**"; exit 1; }
"$PYTHON" -u scripts/realman/probe_ci.py $X/data/MicSig/realman_probe.tar $D $D/probe_ci.json > $D/probe_ci.txt 2>&1 || { status_alert "RealMAN report for $l: probe_ci failed**"; exit 1; }
cat $D/probe_ci.txt
G=$X/exp/ssamba_pretrain/$l/grad_norm.jsonl; CF=""
if [ -f "$G" ]; then
	CF=$("$PYTHON" -c "
import json; g={}
for x in open('$G'): r=json.loads(x); g[r['step']]=r['clipped']
print(f'{sum(g.values())/len(g):.4f} {len(g)}')")
	set -- $CF; echo "clip fraction $1 over $2 steps"
	"$PYTHON" -c "import sys; sys.exit(0 if float('$1') > 0.05 else 1)" && status_alert "FLAG: $l clipping fired on $1 of steps (> 5 %; pre-registered flag, not a stop)**"
fi
T=$(grep -E "^$l |^\[rule\]" $D/probe_ci.txt | grep -E "^$l |SAC_HELPS_ON_REAL_CLIPPED|context_sac_rm_clip" | head -4 | tr '\n' ';' | tr -s ' ')
status_alert "RealMAN eval $l done: $T clip fraction ${CF:-n/a}; full: $D/probe_ci.txt**"
