#!/bin/bash
#SBATCH --job-name=c4sc2_dry
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,282,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# c4sc2 dry run (Yotam 12-08 23:25; decisions b005523): 120 steps of the launch args + config diff vs specobj_clipsc2
# (only clip_target may differ). Prints "[dry run] PASS" or FAIL.
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$HOME/sac-ssamba/env.sh"
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src
X=/scratch200/yotams2/SAC-SAR-SSL; OUT=$X/exp/_dry_c4sc2
rm -rf "$OUT"
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "git $(git -C "$REPO_ROOT" rev-parse --short HEAD)$(git -C "$REPO_ROOT" diff --quiet || echo -dirty)"
source "$REPO_ROOT/scripts/specobj_args.sh"
cd "$REPO_ROOT/code"
"$PYTHON" -u spec_objective_pretrain.py --tar "$SC2TAR" --exp-dir "$OUT" "${ARGS_C4SC2[@]}" --max-steps 120 --num-val 512 --log-every 10
echo "===== config diff vs specobj_clipsc2"
ok=1
"$PYTHON" -u _args_diff.py "$OUT/args.json" "$X/exp/joint_pretrain/specobj_clipsc2/args.json" --allow clip_target || ok=0
"$PYTHON" - "$OUT" <<'PY' || ok=0
import json, math, sys
L = [json.loads(l) for l in open(f'{sys.argv[1]}/log.jsonl')]; tr = [r for r in L if 's_per_step' in r]
A = json.load(open(f'{sys.argv[1]}/args.json'))
print(f"[dry] steps {tr[-1]['step']}; clip_sac first/last {tr[0].get('clip_sac')} / {tr[-1].get('clip_sac')}; ce {tr[0]['ce']:.3f} -> {tr[-1]['ce']:.3f}; s/step {sum(r['s_per_step'] for r in tr[1:]) / max(1, len(tr) - 1):.2f}")
good = tr[-1]['step'] == 120 and 'clip_sac' in tr[-1] and all(math.isfinite(r['loss']) for r in tr) and A['clip_target'] == 'median' and A['clip_sac_lambda'] == 0.11797370865446653
print('[dry] checks', 'ok' if good else 'FAILED'); sys.exit(0 if good else 1)
PY
[ $ok = 1 ] && echo "[dry run] PASS" || echo "[dry run] FAIL"
echo "$(date) done"
