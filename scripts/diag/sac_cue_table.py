""" B1 (2026-12-02 21:25 decision) + B2 groundwork: per-clip SAC cue table and target sharpness.

1. Cue table: the 5 SAC cues of ipd16_sac (SAC_FEATURES), computed exactly as in training
   (ssamba_spatial_pretrain.SSAMBASpatialPretrain.forward: spatial_features_from_stft on the normalised, band-limited
   STFT reim, sample_rate FS, default max_ipd_freq) for every clip of the 1x 'pretrain' split (50,000, tar order = the
   dataset index). Saved as cues_pretrain.npy (50000, 5) float32, raw (un-normalised). The dataset is deterministic, so
   this table equals the online cues of each clip.
2. Target sharpness for ipd16_sac as trained: z-norm (v - mean) / (3 std + 1e-6), clamp +-1, with the run's
   feature_stats (from its log), w = exp(-(d / sigma)^2), diagonal masked, row-normalised (model._calc_single_feat_sim_loss,
   non-factorised). Per anchor: entropy H (nats) and effective neighbours exp(H), out of B-1. Random batches of B=128
   (seeded), as the shuffled training loader draws them.
   Also for the shuffled cues (table[perm], one fixed seeded permutation) and for C4's clip targets
   (eg18_pretrain.npy, factorised groups, sigma_g = group median / sqrt(ln 2), the same row normalisation).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--tar', default='/scratch200/yotams2/SAC-SAR-SSL/data/MicSig/simu_pretrain.tar')
ap.add_argument('--out', default='/scratch200/yotams2/SAC-SAR-SSL/exp/_diag/sac_cues')
ap.add_argument('--num-train', type=int, default=50000)
ap.add_argument('--bs', type=int, default=128)
ap.add_argument('--sigma', type=float, default=0.613)
ap.add_argument('--n-batches', type=int, default=200)
ap.add_argument('--batch-seed', type=int, default=0)
ap.add_argument('--perm-seed', type=int, default=20261202)
ap.add_argument('--c4-cues', default='/scratch200/yotams2/SAC-SAR-SSL/exp/eg18_cues')
ap.add_argument('--skip-table', action='store_true', help='reuse cues_pretrain.npy')
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

# ipd16_sac feature_stats, printed at its start ([stats] lines; seed-deterministic, identical in logs 23699452/54/56)
STATS = {'coherence_low': (0.817909, 0.067358), 'coherence_mid': (0.514616, 0.135593),
		 'coherence_high': (0.355603, 0.071664), 'gcc_phat_max': (0.154874, 0.062656), 'tdoa': (0.000016, 0.000212)}

table_path = os.path.join(args.out, 'cues_pretrain.npy')
if not args.skip_table:
	import torch
	sys.path.insert(0, os.path.expanduser('~/SAC-SAR-SSL/code'))
	import ssamba_spatial_pretrain as P
	at_module = P.at_module
	dev = 'cuda' if torch.cuda.is_available() else 'cpu'
	ds = P.TarMicSigDataset(args.tar, 'pretrain', args.num_train)
	ld = torch.utils.data.DataLoader(ds, batch_size=256, shuffle=False, num_workers=int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
	stft_mod = at_module.STFT(win_len=P.WIN_LEN, win_shift_ratio=P.WIN_SHIFT_RATIO, nfft=P.NFFT).to(dev)
	rows, t0 = [], time.time()
	with torch.no_grad():
		for i, sig in enumerate(ld):
			_, reim = P.stft_reim(stft_mod, sig.to(dev))
			f = at_module.spatial_features_from_stft(torch.view_as_complex(reim.contiguous()), sample_rate=P.FS)
			rows.append(torch.stack([f[k].float() for k in P.SAC_FEATURES], 1).cpu().numpy())
			if i % 20 == 0:
				print(f'[table] batch {i}/{len(ld)} {time.time() - t0:.0f}s', flush=True)
	T = np.concatenate(rows).astype(np.float32)
	assert T.shape == (len(ds), 5) and np.isfinite(T).all(), T.shape
	np.save(table_path, T)
	json.dump({'features': P.SAC_FEATURES, 'tar': args.tar, 'split': 'pretrain', 'n': len(ds), 'order': 'dataset index (tar order)'},
			  open(os.path.join(args.out, 'cues_pretrain.json'), 'w'), indent=1)
T = np.load(table_path)
feats = ['coherence_low', 'coherence_mid', 'coherence_high', 'gcc_phat_max', 'tdoa']
print('[table] shape', T.shape, 'table mean/std vs run stats:')
for j, k in enumerate(feats):
	print(f'   {k:15s} table {T[:, j].mean():.6f} / {T[:, j].std():.6f}   run {STATS[k][0]:.6f} / {STATS[k][1]:.6f}')

mu = np.array([STATS[k][0] for k in feats]); sd = np.array([STATS[k][1] for k in feats])
Z = np.clip((T - mu) / (3 * sd + 1e-6), -1, 1)
print('[table] clamp fraction per cue', np.round((np.abs((T - mu) / (3 * sd + 1e-6)) >= 1).mean(0), 4).tolist())

rng = np.random.default_rng(args.batch_seed)
N, B = len(T), args.bs
batches = [rng.permutation(N)[:B] for _ in range(args.n_batches)]
off = ~np.eye(B, dtype=bool)


def sharpness(C, sigma):
	""" per-anchor entropy (nats) and exp(entropy) of the row-normalised, diagonal-masked Gaussian targets """
	H = []
	for b in batches:
		c = C[b].astype(np.float64)
		d = np.sqrt(((c[:, None] - c[None]) ** 2).sum(-1))
		w = np.exp(-(d / sigma) ** 2) * off
		wn = w / (w.sum(1, keepdims=True) + 1e-8)
		H.append(-(wn * np.log(wn + 1e-12)).sum(1))
	H = np.concatenate(H)
	E = np.exp(H)
	return {'eff_mean': float(E.mean()), 'eff_p10': float(np.percentile(E, 10)), 'eff_p50': float(np.median(E)),
			'eff_p90': float(np.percentile(E, 90)), 'H_mean': float(H.mean()), 'logBm1': math.log(B - 1),
			'H_over_logBm1': float(H.mean() / math.log(B - 1)), 'n_anchors': int(len(H))}


res = {'B': B, 'n_batches': args.n_batches, 'batch_seed': args.batch_seed}
res['ipd16_sac'] = sharpness(Z, args.sigma)
perm = np.random.default_rng(args.perm_seed).permutation(N)
res['ipd16_sac_shuffled'] = sharpness(Z[perm], args.sigma)
res['ipd16_sac_shuffled']['perm_seed'] = args.perm_seed
res['ipd16_sac_shuffled']['perm_fixed_points'] = int((perm == np.arange(N)).sum())
# sigma context: median off-diagonal distance of the normalised cues
dm = []
for b in batches[:50]:
	c = Z[b]
	dm.append(np.sqrt(((c[:, None] - c[None]) ** 2).sum(-1))[off])
res['ipd16_sac']['median_dist'] = float(np.median(np.concatenate(dm)))

E18 = np.load(os.path.join(args.c4_cues, 'eg18_pretrain.npy'))
st = json.load(open(os.path.join(args.c4_cues, 'eg18_stats.json')))
assert len(E18) == N, E18.shape
res['C4'] = {}
for g, idx in st['groups'].items():
	res['C4'][g] = sharpness(E18[:, idx], st['group_medians'][g] / math.sqrt(math.log(2.0)))
res['C4']['mean_over_groups_eff'] = float(np.mean([res['C4'][g]['eff_mean'] for g in st['groups']]))
json.dump(res, open(os.path.join(args.out, 'b1_sharpness.json'), 'w'), indent=1)
np.save(os.path.join(args.out, f'perm_seed{args.perm_seed}.npy'), perm)
print(json.dumps(res, indent=1))
