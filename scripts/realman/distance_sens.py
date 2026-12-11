"""REPORT-ONLY (12-11): sensitivity of the distance probe. (1) drop suspect labels (dist >= 5.999 = likely cap; OfficeRoom3 0.10 m / el 63) from
all splits; (2) paired bootstrap over test source positions (unique scene + az/el/dist) of MAE differences vs ipd16_sac_2x and vs the mean."""
import glob, json, os, sys
import numpy as np
from probe_tdoa import ALPHAS, ridge_fit
tar, emb = sys.argv[1:3]
M = {}
for l in open(tar + '.meta.jsonl'):
	if l.strip():
		m = json.loads(l); M[(m['split'], m['i'])] = m
rng = np.random.default_rng(0)
for filt in (False, True):
	err = {}
	for p in sorted(glob.glob(f'{emb}/*.npz')):
		n = os.path.basename(p)[:-4]
		if n.endswith('_smoke'): continue
		E = np.load(p); Z, Y = {}, {}
		for s in ('train', 'val', 'test'):
			rows = [M[(s, int(i))] for i in E[f'ids_{s}']]
			k = np.array([not filt or 0.3 <= r['dist'] < 5.999 for r in rows])
			Z[s] = E[f'Z_{s}'].astype(np.float64)[k]; Y[s] = np.array([r['dist'] for r in rows])[k]
			if s == 'test': rt = [r for r, q in zip(rows, k) if q]
		mu, sd = Z['train'].mean(0), Z['train'].std(0) + 1e-8; f = lambda x: (x - mu) / sd; X = f(Z['train']); ym = Y['train'].mean()
		best = None
		for a in ALPHAS:
			w = ridge_fit(X, Y['train'] - ym, a); v = np.abs(f(Z['val']) @ w + ym - Y['val']).mean()
			if best is None or v < best[0]: best = (v, w)
		err[n] = np.abs(f(Z['test']) @ best[1] + ym - Y['test'])
	err['mean'] = np.abs(ym - Y['test'])
	key = [(r['scene'], round(r['az'], 1), round(r['el'], 1), round(r['dist'], 2)) for r in rt]
	u = sorted(set(key)); ix = np.array([u.index(q) for q in key]); cnt = np.bincount(ix)
	print(f'== filter {filt}: n {len(key)}, positions {len(u)}, per-split', {s: len(Y[s]) for s in Y})
	B = rng.integers(0, len(u), (4000, len(u)))
	def ci(d):
		t = np.bincount(ix, d); b = t[B].sum(1) / cnt[B].sum(1); return np.percentile(b, [2.5, 97.5]).round(3).tolist()
	for n in sorted(err, key=lambda n: err[n].mean()):
		print(f"{n:16s} MAE {err[n].mean():.3f}  minus sac_2x {ci(err[n] - err['ipd16_sac_2x'])}  minus mean {ci(err[n] - err['mean'])}", flush=True)
