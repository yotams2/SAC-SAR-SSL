#!/bin/bash
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,282,283,284,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Divergence diagnostic (Yotam 12-12; DIAGNOSTIC ONLY, no SAC comparison). ARM = nosac_rm | sac_rm.
# Resume ipd16_<ARM>_clip from its latest.pth (full state: weights, optimizer, RNG, guard window; data order fixed by seed/epoch),
# same config + --diag-log, guard ON, for NSTEPS steps (nosac: to step 5,000). Node-local run dir; logs copied to exp/_diag_div/<ARM>.
# Order: config diff (0-step run) -> 10-step smoke (diag rows complete + finite) -> rest. nosac also runs replay_guard.py first.
set -uo pipefail
ARM=$1; NSTEPS=${2:-600}
REPO_ROOT=$HOME/SAC-SAR-SSL
source "$HOME/sac-ssamba/env.sh"; export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src
X=/scratch200/yotams2/SAC-SAR-SSL; SRC=$X/exp/ssamba_pretrain/ipd16_${ARM}_clip; OUT=$X/exp/_diag_div/$ARM; mkdir -p "$OUT"
L=${TMPDIR:-/tmp}/diagdiv_${SLURM_JOB_ID}; mkdir -p "$L/run"; trap 'rm -rf "$L"' EXIT
case "$(realpath "$L")" in /scratch200*) echo "local dir on /scratch200"; exit 1;; esac
echo "$(date) $(hostname) job $SLURM_JOB_ID $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1): $ARM, $NSTEPS steps"
echo "git $(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo n/a)"
source "$REPO_ROOT/scripts/realman/args.sh"
v=ARGS_${ARM^^}; eval "args=(\"\${$v[@]}\")"
C=$("$PYTHON" -c "import json;print(json.load(open('$SRC/args.json'))['clip_grad_norm'])")
cd "$REPO_ROOT/code"
if [ "$ARM" = nosac_rm ]; then
	"$PYTHON" -u replay_guard.py "$SRC" "$OUT/replay_guard.json" "$X/exp/_diag_div/noise_free.json" 2>&1 | tee "$OUT/replay_guard.txt" || echo "replay_guard FAILED (continuing)"
fi
cp "$SRC/latest.pth" "$L/run/"
S0=$("$PYTHON" -c "import torch;print(torch.load('$L/run/latest.pth',map_location='cpu',weights_only=False)['step'])")
S1=$((S0 + NSTEPS)); [ "$ARM" = nosac_rm ] && S1=5000
echo "[resume] from step $S0 to $S1 (C = $C)"
run() { "$PYTHON" -u ssamba_spatial_pretrain.py --tar "$RM_TAR" --exp-dir "$L/run" "${args[@]}" "${CLIP_EXTRA[@]}" --clip-grad-norm "$C" \
	--num-workers 5 --diag-log "$L/run/diag.jsonl" --max-steps "$1"; }
# 1. config diff: 0-step run writes args.json
run "$S0" > "$L/cfg.txt" 2>&1
"$PYTHON" - "$SRC/args.json" "$L/run/args.json" <<'EOF' || { echo "[diff] FAIL: stop"; exit 1; }
import json, sys
a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
d = {k: (a.get(k, '<absent>'), b.get(k, '<absent>')) for k in set(a) | set(b) if a.get(k, '<absent>') != b.get(k, '<absent>')}
bad = {k: v for k, v in d.items() if k not in ('exp_dir', 'max_steps', 'diag_log')}
print('[diff]', d, '; NOT allowed:', bad or 'none'); sys.exit(1 if bad else 0)
EOF
# 2. smoke: 10 steps, every step one finite diag row
run $((S0 + 10)) > "$L/smoke.txt" 2>&1; rc=$?
"$PYTHON" - "$L/run/diag.jsonl" "$S0" <<'EOF' || { echo "[smoke] FAIL: stop"; tail -20 "$L/smoke.txt"; cp "$L/smoke.txt" "$OUT/"; exit 1; }
import json, math, sys
R = [json.loads(l) for l in open(sys.argv[1])]
s0 = int(sys.argv[2])
need = ['mpc', 'mpg', 'loss', 'mpc_logit_max', 'mpc_pos_mean', 'mpc_tgt_norm_max', 'mpc_pred_norm_max', 'enc_out_norm_max', 'dtype']
ok = [r['step'] for r in R] == list(range(s0, s0 + 10)) and all(k in r for r in R for k in need) and \
	all(math.isfinite(v) for r in R for v in r.values() if isinstance(v, float))
print('[smoke] rows', len(R), 'keys', sorted(R[0])[:40], 'OK' if ok else 'FAIL'); sys.exit(0 if ok else 1)
EOF
# 3. the rest (continues from the smoke's latest.pth: same RNG / data order)
run "$S1" > "$L/train.txt" 2>&1; rc=$?
echo "[train] exit $rc; $(grep -h 'GUARD FIRED' "$L/train.txt" | tail -1)"
for f in diag.jsonl log.jsonl grad_norm.jsonl GUARD_FIRED.json args.json; do [ -f "$L/run/$f" ] && cp "$L/run/$f" "$OUT/"; done
cp "$L"/{cfg,smoke,train}.txt "$OUT/" 2>/dev/null
echo "$(date) done"
