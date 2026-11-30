#!/bin/bash
#SBATCH --job-name=ia_dry
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out

# Interaural-only pilot dry run (card EXP-20261130-interaural, 11-30): input checks (_interaural_check.py); a 20-step
# replay of ipd16_sac's recorded args.json with today's code (its step-20 losses vs its own log.jsonl: verifies config +
# code); 40 steps each of A1 (ipd3 + SAC) and A2 (ipd3, no SAC) with exactly the launch args (+ --max-steps, --num-val);
# args.json diff A1 vs ipd16_sac and A2 vs A1. V100 (compute-0-300) allowed for this dry run only (Yotam 11-30). Exp dirs under exp/_smoke_interaural (deleted after reading).
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$HOME/sac-ssamba/env.sh"
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src
X=/scratch200/yotams2/SAC-SAR-SSL
TAR=$X/data/MicSig/simu_pretrain.tar
REF=$X/exp/ssamba_pretrain/ipd16_sac
OUT=$X/exp/_smoke_interaural
rm -rf "$OUT"; mkdir -p "$OUT"
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "git $(git -C "$REPO_ROOT" rev-parse --short HEAD)$(git -C "$REPO_ROOT" diff --quiet || echo -dirty)"
cd "$REPO_ROOT/code"
"$PYTHON" -u _interaural_check.py "$TAR" "$REF/encoder_final.pth"
SMOKE=(--num-val 512 --num-workers 5)
echo "===== replay ipd16_sac (args.json), 20 steps"
"$PYTHON" -u ssamba_spatial_pretrain.py --tar "$TAR" --exp-dir "$OUT/replay" --sac-lambda 0.02 --max-steps 20 "${SMOKE[@]}"
echo "===== A1 (ipd3 + SAC), 40 steps"
"$PYTHON" -u ssamba_spatial_pretrain.py --tar "$TAR" --exp-dir "$OUT/a1" --input ipd3 --sac-lambda 0.02 --max-steps 40 "${SMOKE[@]}"
echo "===== A2 (ipd3, no SAC), 40 steps"
"$PYTHON" -u ssamba_spatial_pretrain.py --tar "$TAR" --exp-dir "$OUT/a2" --input ipd3 --max-steps 40 "${SMOKE[@]}"
"$PYTHON" - "$REF" "$OUT" <<'PY'
import json, sys
ref, out = sys.argv[1], sys.argv[2]
load = lambda d: json.load(open(f'{d}/args.json'))
R, P, A1, A2 = load(ref), load(f'{out}/replay'), load(f'{out}/a1'), load(f'{out}/a2')
smoke = {'exp_dir', 'max_steps', 'num_val'}
def diff(a, b):
	return {k: (a.get(k, '<absent>'), b.get(k, '<absent>')) for k in sorted(set(a) | set(b)) if a.get(k, '<absent>') != b.get(k, '<absent>') and k not in smoke}
print('[diff] replay vs ipd16_sac:', diff(R, P))
print('[diff] A1 vs ipd16_sac   :', diff(R, A1))
print('[diff] A2 vs A1          :', diff(A1, A2))
def step(d, s):
	return next(json.loads(l) for l in open(f'{d}/log.jsonl') if l.startswith('{"step": %d,' % s) and '"mpg"' in l)
a, b = step(ref, 20), step(f'{out}/replay', 20)
print('[replay] step 20 ipd16_sac log :', {k: round(a[k], 4) for k in ('mpg', 'acc', 'mpc', 'sac', 'loss')})
print('[replay] step 20 today         :', {k: round(b[k], 4) for k in ('mpg', 'acc', 'mpc', 'sac', 'loss')})
# tolerance (Yotam 11-30: another GPU won't reproduce the log bit for bit): losses within 2 % relative, acc within 0.02
rel = {k: abs(b[k] - a[k]) / abs(a[k]) for k in ('mpg', 'mpc', 'sac', 'loss')}
ok = all(v <= 0.02 for v in rel.values()) and abs(b['acc'] - a['acc']) <= 0.02
print('[replay] relative diffs', {k: f'{v:.2%}' for k, v in rel.items()}, f"acc abs {abs(b['acc'] - a['acc']):.4f}",
      '->', 'REPLAY PASS (tol 2 % / 0.02)' if ok else 'REPLAY FAIL')
ok_diff = set(diff(R, A1)) == {'input'} and set(diff(A1, A2)) == {'sac_lambda'} and set(diff(R, P)) <= {'input'}
print('[diff]', 'CONFIG DIFFS AS INTENDED' if ok_diff else 'CONFIG DIFF UNEXPECTED')
for d in ('a1', 'a2'):
	r = step(f'{out}/{d}', 20); r40 = step(f'{out}/{d}', 40)
	print(f'[{d}] step 20 / 40:', {k: (round(r[k], 4), round(r40[k], 4)) for k in ('mpg', 'acc', 'mpc', 'sac', 'loss') if k in r},
	      's/step', round(r40['s_per_step'], 2))
PY
echo "$(date) done"
