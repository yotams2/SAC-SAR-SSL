#!/bin/bash
#SBATCH --job-name=s2b_gate
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=24:00:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out

# S2b weight rule (card EXP-20261130-stage2, pre-registered): wait until S2a (stage2_s2a) has logged its grad shares at
# steps 200..300 (every 20 steps; warm-up = 195 steps), take r = median r_hsic over those steps, W = 0.5 / r, write
# stage2_s2a/s2b_weight.json, submit S2b (same args + --hsic-lambda W) and its eval gate, then check that S2b's
# args.json differs from S2a's in hsic_lambda only (else cancel S2b). Exits 1 if S2a stops before step 300.
# Usage, from the SAC-SAR-SSL root (launch_stage2.sh): sbatch scripts/stage2_s2b_gate.sbatch <s2a first piece> <common args...>
set -euo pipefail
PIECE=$1; shift
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
cd "$REPO_ROOT"
X=/scratch200/yotams2/SAC-SAR-SSL/exp/joint_pretrain
A=$X/stage2_s2a B=$X/stage2_s2b
echo "$(date) s2b gate: waiting for $A grad shares at steps 200..300 (first piece $PIECE)"
while true; do
	if [ -f "$A/log.jsonl" ] && python3 - "$A/log.jsonl" <<'PY'
import json, sys
recs = [json.loads(l) for l in open(sys.argv[1]) if '"grad_share"' in l]
sys.exit(0 if any(r['step'] >= 300 for r in recs) else 1)
PY
	then break; fi
	p=$PIECE; while [ -s "$A/.chained_$p" ]; do p=$(cat "$A/.chained_$p"); done  # newest piece (a crash cancels it)
	st=$(sacct -j "$p" -X -n -o State 2>/dev/null | head -1 | tr -d ' ')
	case "$st" in FAILED|CANCELLED*|OUT_OF_ME*|NODE_FAIL) echo "S2a newest piece $p is $st before step 300: no S2b"; exit 1;; esac
	sleep 120
done
W=$(python3 - "$A/log.jsonl" "$A/s2b_weight.json" <<'PY'
import json, statistics, sys
recs = [json.loads(l) for l in open(sys.argv[1]) if '"grad_share"' in l]
sel = {r['step']: r['grad_share']['r_hsic'] for r in recs if 200 <= r['step'] <= 300}
r = statistics.median(sel.values())
W = 0.5 / r
json.dump({'rule': 'W = 0.5 / median r_hsic over steps 200..300 of S2a (after the 195-step warm-up)',
           'r_hsic_by_step': sel, 'r_median': r, 'W': W}, open(sys.argv[2], 'w'), indent=1)
print(f'{W:.4g}')
PY
)
echo "$(date) r_hsic -> W = $W ($(cat "$A/s2b_weight.json" | tr -d '\n '))"
export TRAINER=stage2_pretrain.py PAIRED_TAR=/scratch200/yotams2/SAC-SAR-SSL/data/MicSig/simu_pretrain.tar
b=$(sbatch --parsable ${EXCLUDE:+--exclude=$EXCLUDE} --job-name=s2b scripts/swap_pretrain.sbatch stage2_s2b "$@" --hsic-lambda "$W")
gb=$(sbatch --parsable --dependency=afterany:$b scripts/pretrain_gate.sbatch $B $b scripts/evals/stage2_s2b.sh)
echo "S2b piece $b, eval gate $gb"
for i in $(seq 1 720); do [ -s "$B/args.json" ] && break; sleep 60; done
python3 - "$A/args.json" "$B/args.json" <<'PY' || { echo "config diff check FAILED: cancelling S2b"; scancel "$b"; [ -s "$B/.chained_$b" ] && scancel "$(cat "$B/.chained_$b")"; exit 1; }
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
diff = {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}
print('[check] S2a vs S2b args.json differences:', diff)
sys.exit(0 if set(diff) == {'exp_dir', 'hsic_lambda'} else 1)
PY
echo "$(date) config diff OK"
