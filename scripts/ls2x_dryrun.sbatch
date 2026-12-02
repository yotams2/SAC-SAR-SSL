#!/bin/bash
#SBATCH --job-name=ls2x_dry
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,282,283,284,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# 2x dry run (Yotam 12-02 20:25 §3 / 21:25 / 23:09): ipd16_sac_2x and ipd16_nosac_2x launch args, 40 steps each, + a 20-step
# 1x replay (today's code, trainer defaults). Config diff vs ipd16_sac / ipd16_nosac: only extra_tar, nepoch (15),
# lr_patience (1) may differ; keys added since the reference = trainer defaults (= the replay). Also: train size 100,000,
# steps/epoch 781 (15 ep = 11,715 steps vs 1x 30 ep = 11,700), first + last clip of the extra tar readable.
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$HOME/sac-ssamba/env.sh"
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src
X=/scratch200/yotams2/SAC-SAR-SSL
TAR=$X/data/MicSig/simu_pretrain.tar
EXTRA=$X/data/MicSig/simu_ls2x_pretrain.tar
OUT=$X/exp/_smoke_ls2x
rm -rf "$OUT"; mkdir -p "$OUT"
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "git $(git -C "$REPO_ROOT" rev-parse --short HEAD)$(git -C "$REPO_ROOT" diff --quiet || echo -dirty)"
cd "$REPO_ROOT/code"
SMOKE=(--num-val 512 --num-workers 5)
TWOX=(--extra-tar "$EXTRA" --nepoch 15 --lr-patience 1)
"$PYTHON" -u ssamba_spatial_pretrain.py --tar "$TAR" --exp-dir "$OUT/replay" --sac-lambda 0.02 --max-steps 20 "${SMOKE[@]}"
"$PYTHON" -u ssamba_spatial_pretrain.py --tar "$TAR" --exp-dir "$OUT/sac_2x" --sac-lambda 0.02 "${TWOX[@]}" --max-steps 40 "${SMOKE[@]}"
"$PYTHON" -u ssamba_spatial_pretrain.py --tar "$TAR" --exp-dir "$OUT/nosac_2x" "${TWOX[@]}" --max-steps 40 "${SMOKE[@]}"
"$PYTHON" - "$X/exp/ssamba_pretrain" "$OUT" "$TAR" "$EXTRA" <<'PY'
import json, sys
sys.path.insert(0, '.')
import ssamba_spatial_pretrain as P
E, O, tar, extra = sys.argv[1:5]
load = lambda d: json.load(open(f'{d}/args.json'))
rep = load(f'{O}/replay'); allow = {'extra_tar', 'nepoch', 'lr_patience'}; local = {'exp_dir', 'max_steps', 'num_val'}
ok = True
for arm, ref in (('sac_2x', 'ipd16_sac'), ('nosac_2x', 'ipd16_nosac')):
	N, R = load(f'{O}/{arm}'), load(f'{E}/{ref}')
	d = {k: (R.get(k, '<absent>'), N.get(k)) for k in set(R) | set(N) if k not in local and N.get(k, '<absent>') != R.get(k, rep.get(k, '<absent>'))}
	bad = {k: v for k, v in d.items() if k not in allow}
	print(f'[diff] {arm} vs {ref}: allowed {dict((k, v) for k, v in d.items() if k in allow)}; NOT allowed {bad or "none"}')
	ok &= not bad and N['nepoch'] == 15 and N['lr_patience'] == 1 and N['extra_tar'] == [extra]
a = P.TarMicSigDataset(tar, 'pretrain', 50000); b = P.TarMicSigDataset(extra, 'pretrain', 50000)
x0, x1 = b[0], b[len(b) - 1]
print(f'[data] 1x {len(a)} + 2x {len(b)} = {len(a) + len(b)} clips; steps/epoch {(len(a) + len(b)) // 128}; 15 ep = {15 * ((len(a) + len(b)) // 128)} steps (1x 30 ep = {30 * (len(a) // 128)}); extra clip shape {x0.shape} {x1.shape}')
ok &= len(b) == 50000 and x0.shape == a[0].shape
# normalisation statistics (Yotam 12-02 23:20): 1x procedure reproduced on the combined set (quirk reproduced, not fixed)
import torch, numpy as np
ns = lambda d: json.load(open(f'{O}/{d}/norm_stats.json'))
R1, S2, N2 = ns('replay'), ns('sac_2x'), ns('nosac_2x')
ck = torch.load(f'{E}/ipd16_sac/encoder_final.pth', map_location='cpu', weights_only=False)['meta']
m1, s1 = np.ravel(ck['in_mean']), np.ravel(ck['in_std'])
LOG1 = {'coherence_low': (0.817909, 0.067358), 'coherence_mid': (0.514616, 0.135593), 'coherence_high': (0.355603, 0.071664),
		'gcc_phat_max': (0.154874, 0.062656), 'tdoa': (0.000016, 0.000212)}  # ipd16_sac's logged [stats] (logs 23699452/54/56)
rep_in = np.allclose(R1['input_mean'], m1, rtol=1e-5, atol=1e-6) and np.allclose(R1['input_std'], s1, rtol=1e-5, atol=1e-6)
rep_cue = all(abs(R1['sac_feature_stats'][k]['mean'] - v[0]) < 1e-6 and abs(R1['sac_feature_stats'][k]['std'] - v[1]) < 1e-6 for k, v in LOG1.items())
print(f'[stats] 1x replay reproduces ipd16_sac: input stats {rep_in}, cue stats {rep_cue}  (procedure reproducible exactly)')
for arm, J in (('sac_2x', S2), ('nosac_2x', N2)):
	fin = torch.load(f'{O}/{arm}/encoder_final.pth', map_location='cpu', weights_only=False)['meta']
	used = np.allclose(np.ravel(fin['in_mean']), J['input_mean']) and np.allclose(np.ravel(fin['in_std']), J['input_std'])
	is1x = np.allclose(J['input_mean'], m1) and np.allclose(J['input_std'], s1)
	print(f'[stats] {arm}: source "{J["source"]}"; checkpoint carries these stats: {used}; identical to 1x stats: {is1x}')
	ok &= used and not is1x and J['source'].startswith('computed')
sh_m = (np.array(S2['input_mean']) - m1) / s1; sh_s = (np.array(S2['input_std']) - s1) / s1
print('[stats] 2x vs 1x input channels: mean shift (1x std units)', np.round(sh_m, 3).tolist(), '; std change (fraction of 1x std)', np.round(sh_s, 3).tolist())
print('[stats] nosac_2x input == sac_2x input (same procedure, same seed):', np.allclose(N2['input_mean'], S2['input_mean']) and np.allclose(N2['input_std'], S2['input_std']))
for k, (mu, sd) in LOG1.items():
	f2 = S2['sac_feature_stats'][k]
	print(f'[stats] cue {k:15s}: mean {mu:.6f} -> {f2["mean"]:.6f} (shift {(f2["mean"] - mu) / sd:+.3f} 1x std), std {sd:.6f} -> {f2["std"]:.6f} ({f2["std"] / sd - 1:+.3f})')
ok &= rep_in and rep_cue
print('[dry run] ' + ('PASS' if ok else 'FAIL'))
PY
for a in replay sac_2x nosac_2x; do echo "== $a"; grep -m2 '"step": 20,\|"step": 40,' "$OUT/$a/log.jsonl" | cut -c1-240; grep -m1 "\[data\]" -r "$OUT/$a" 2>/dev/null || true; done
echo "$(date) done"
