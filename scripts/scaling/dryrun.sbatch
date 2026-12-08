#!/bin/bash
#SBATCH --job-name=scale_dry
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,282,283,284,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Data-scaling dry run (Yotam 12-08 23:25; decisions b005523): ipd16_{sac,nosac}_{d25,d50} launch args, 40 steps each, + a
# 20-step 1x replay (today's code, trainer defaults). Config diff vs ipd16_sac / ipd16_nosac: only train_subset, nepoch,
# lr_patience may differ. Also: subsets nested + sizes, train size, steps/epoch and total steps, stats recomputed on the
# subset with the 1x procedure (replay reproduces ipd16_sac's stats exactly), subset vs 1x stat shifts. Prints [dry run] PASS/FAIL.
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$HOME/sac-ssamba/env.sh"
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src
X=/scratch200/yotams2/SAC-SAR-SSL
TAR=$X/data/MicSig/simu_pretrain.tar
SUB=$X/data/MicSig/subsets_1x
OUT=$X/exp/_smoke_scale
rm -rf "$OUT"; mkdir -p "$OUT"
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "git $(git -C "$REPO_ROOT" rev-parse --short HEAD)$(git -C "$REPO_ROOT" diff --quiet || echo -dirty)"
source "$REPO_ROOT/scripts/scaling/args.sh"
cd "$REPO_ROOT/code"
SMOKE=(--num-val 512 --num-workers 5)
"$PYTHON" -u ssamba_spatial_pretrain.py --tar "$TAR" --exp-dir "$OUT/replay" --sac-lambda 0.02 --max-steps 20 "${SMOKE[@]}"
for a in sac_d25 nosac_d25 sac_d50 nosac_d50; do
	v=ARGS_${a^^}; eval "args=(\"\${$v[@]}\")"
	echo "===== $a: ${args[*]}"
	"$PYTHON" -u ssamba_spatial_pretrain.py --tar "$TAR" --exp-dir "$OUT/$a" "${args[@]}" --max-steps 40 "${SMOKE[@]}"
done
"$PYTHON" - "$X/exp/ssamba_pretrain" "$OUT" "$SUB" <<'PY'
import json, sys, torch, numpy as np
E, O, SUB = sys.argv[1:4]
load = lambda d: json.load(open(f'{d}/args.json'))
rep = load(f'{O}/replay'); allow = {'train_subset', 'nepoch', 'lr_patience'}; local = {'exp_dir', 'max_steps', 'num_val', 'num_workers'}
ids = {k: [int(l) for l in open(f'{SUB}/1x_{k}.txt') if l.strip()] for k in ('d25', 'd50')}
ok = len(ids['d25']) == 12500 and len(ids['d50']) == 25000 and set(ids['d25']) <= set(ids['d50']) and len(set(ids['d50'])) == 25000
print(f'[subsets] d25 {len(ids["d25"])}, d50 {len(ids["d50"])}, nested {set(ids["d25"]) <= set(ids["d50"])}')
EXP = {'d25': (120, 8, 97, 11640), 'd50': (60, 4, 195, 11700)}
for arm in ('sac_d25', 'nosac_d25', 'sac_d50', 'nosac_d50'):
	ref = 'ipd16_' + arm.split('_')[0]; k = arm.split('_')[1]
	N, R = load(f'{O}/{arm}'), load(f'{E}/{ref}')
	d = {key: (R.get(key, '<absent>'), N.get(key)) for key in set(R) | set(N) if key not in local and N.get(key, '<absent>') != R.get(key, rep.get(key, '<absent>'))}
	bad = {key: v for key, v in d.items() if key not in allow}
	print(f'[diff] {arm} vs {ref}: allowed {dict((key, v) for key, v in d.items() if key in allow)}; NOT allowed {bad or "none"}')
	ne, pat, spe, tot = EXP[k]
	ok &= not bad and N['nepoch'] == ne and N['lr_patience'] == pat and N['train_subset'] == f'{SUB}/1x_{k}.txt'
	L = [json.loads(l) for l in open(f'{O}/{arm}/log.jsonl')]
	ep = [r['epoch'] for r in L if 's_per_step' in r][-1]; st = [r['step'] for r in L if 's_per_step' in r][-1]
	spe_seen = round(st / ep)
	print(f'[steps] {arm}: steps/epoch {spe_seen} (expected {spe}); {ne} ep = {ne * spe_seen} steps (1x 30 ep = 11700)')
	ok &= spe_seen == spe
ns = lambda d: json.load(open(f'{O}/{d}/norm_stats.json'))
R1 = ns('replay')
ck = torch.load(f'{E}/ipd16_sac/encoder_final.pth', map_location='cpu', weights_only=False)['meta']
m1, s1 = np.ravel(ck['in_mean']), np.ravel(ck['in_std'])
LOG1 = {'coherence_low': (0.817909, 0.067358), 'coherence_mid': (0.514616, 0.135593), 'coherence_high': (0.355603, 0.071664),
		'gcc_phat_max': (0.154874, 0.062656), 'tdoa': (0.000016, 0.000212)}  # ipd16_sac's logged [stats] (logs 23699452/54/56)
rep_in = np.allclose(R1['input_mean'], m1, rtol=1e-5, atol=1e-6) and np.allclose(R1['input_std'], s1, rtol=1e-5, atol=1e-6)
rep_cue = all(abs(R1['sac_feature_stats'][k]['mean'] - v[0]) < 1e-6 and abs(R1['sac_feature_stats'][k]['std'] - v[1]) < 1e-6 for k, v in LOG1.items())
print(f'[stats] 1x replay reproduces ipd16_sac: input stats {rep_in}, cue stats {rep_cue}')
ok &= rep_in and rep_cue
for arm in ('sac_d25', 'nosac_d25', 'sac_d50', 'nosac_d50'):
	J = ns(arm)
	fin = torch.load(f'{O}/{arm}/encoder_final.pth', map_location='cpu', weights_only=False)['meta']
	used = np.allclose(np.ravel(fin['in_mean']), J['input_mean']) and np.allclose(np.ravel(fin['in_std']), J['input_std'])
	is1x = np.allclose(J['input_mean'], m1) and np.allclose(J['input_std'], s1)
	sh_m = (np.array(J['input_mean']) - m1) / s1; sh_s = (np.array(J['input_std']) - s1) / s1
	print(f'[stats] {arm}: source "{J["source"]}"; checkpoint carries them {used}; identical to 1x {is1x}; input mean shift (1x std) '
		  f'{np.round(sh_m, 3).tolist()}, std change {np.round(sh_s, 3).tolist()}')
	ok &= used and not is1x and J['source'].startswith('computed')
	if arm.startswith('sac'):
		ok &= set(J['sac_feature_stats']) == set(LOG1)
		for k, (mu, sd) in LOG1.items():
			f2 = J['sac_feature_stats'][k]
			print(f'[stats]   cue {k:15s}: mean {mu:.6f} -> {f2["mean"]:.6f} ({(f2["mean"] - mu) / sd:+.3f} 1x std), std {sd:.6f} -> {f2["std"]:.6f} ({f2["std"] / sd - 1:+.3f})')
for k in ('d25', 'd50'):
	a, b = ns(f'sac_{k}'), ns(f'nosac_{k}')
	print(f'[stats] {k}: nosac input stats == sac input stats (same procedure, same seed): {np.allclose(a["input_mean"], b["input_mean"]) and np.allclose(a["input_std"], b["input_std"])}')
print('[dry run] ' + ('PASS' if ok else 'FAIL'))
PY
for a in replay sac_d25 nosac_d25 sac_d50 nosac_d50; do echo "== $a"; grep -m1 '"step": 20,' "$OUT/$a/log.jsonl" | cut -c1-240; done
echo "$(date) done"
