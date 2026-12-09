#!/bin/bash
#SBATCH --job-name=sc2s2_dry
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,282,284,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Seed-2 dry run (Yotam 12-09 08:00; decisions 012b9b0). ARM = clip | c4: 120 steps of the launch args + config diff vs
# the seed-1 run's args.json (only seed may differ). Prints "[dry run] PASS" or FAIL.
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$HOME/sac-ssamba/env.sh"
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src
ARM=$1
X=/scratch200/yotams2/SAC-SAR-SSL; OUT=$X/exp/_dry_sc2s2_$ARM
rm -rf "$OUT"
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) ARM $ARM"
source "$REPO_ROOT/scripts/specobj_args.sh"
case $ARM in clip) A=("${ARGS_CLIPSC2_S2[@]}"); REF=specobj_clipsc2;; c4) A=("${ARGS_C4SC2_S2[@]}"); REF=specobj_c4sc2;; *) echo "ARM clip|c4"; exit 1;; esac
cd "$REPO_ROOT/code"
"$PYTHON" -u spec_objective_pretrain.py --tar "$SC2TAR" --exp-dir "$OUT" "${A[@]}" --max-steps 120 --num-val 512 --log-every 10
echo "===== config diff vs $REF"
ok=1
"$PYTHON" -u _args_diff.py "$OUT/args.json" "$X/exp/joint_pretrain/$REF/args.json" --allow seed || ok=0
"$PYTHON" - "$OUT" <<'PY' || ok=0
import json, math, sys
L = [json.loads(l) for l in open(f'{sys.argv[1]}/log.jsonl')]; tr = [r for r in L if 's_per_step' in r]
A = json.load(open(f'{sys.argv[1]}/args.json'))
print(f"[dry] steps {tr[-1]['step']}; seed {A['seed']}; clip_target {A['clip_target']}; lambda_c {A['clip_sac_lambda']}; clip_sac {tr[0].get('clip_sac')} -> {tr[-1].get('clip_sac')}; eff nb {tr[-1].get('clip_eff_nb')}; ce {tr[0]['ce']:.3f} -> {tr[-1]['ce']:.3f}")
good = tr[-1]['step'] == 120 and A['seed'] == 2 and A['clip_sac_lambda'] == 0.11797370865446653 and all(math.isfinite(r['loss']) for r in tr)
print('[dry] checks', 'ok' if good else 'FAILED'); sys.exit(0 if good else 1)
PY
[ $ok = 1 ] && echo "[dry run] PASS" || echo "[dry run] FAIL"
rm -rf "$OUT"   # dry-run outputs not kept (Yotam 12-09: dry-run dirs deleted)
echo "$(date) done"
