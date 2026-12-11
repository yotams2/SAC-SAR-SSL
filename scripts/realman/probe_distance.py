"""REPORT-ONLY (Yotam 12-11): frozen ridge probes of source distance (m) and elevation (deg) on RealMAN. Same probe tar, splits,
standardisation and alpha grid as probe_tdoa.py; alpha by val MAE per target; test = 7 held-out scenes (clip mean + scene mean).
No rules; nothing here may be used for selection.   usage: python probe_distance.py PROBE_TAR EMB_DIR OUT_JSON"""
import glob, json, os, sys
import numpy as np
from probe_tdoa import ALPHAS, ridge_fit

tar, emb, out = sys.argv[1:4]
META = {}
for l in open(tar + '.meta.jsonl'):
	if l.strip():
		m = json.loads(l); META[(m['split'], m['i'])] = m
T = ('dist', 'el')
S = ('train', 'val', 'test')
R = {'labels': {}, 'models': {}, 'note': 'report-only, Yotam 2026-12-11'}
for s in S:
	rows = [m for (sp, _), m in META.items() if sp == s]
	bad = [m['stem'] for m in rows if not (0 < m['dist'] < 100 and -90 <= m['el'] <= 90)]
	assert not bad, (s, len(bad), bad[:5])
	R['labels'][s] = {}
	for t in T:
		v = np.array([m[t] for m in rows])
		by = {}
		for m in rows: by.setdefault(m['scene'], []).append(m[t])
		gm = v.mean(); bet = sum(len(x) * (np.mean(x) - gm) ** 2 for x in by.values()) / ((v - gm) ** 2).sum()
		R['labels'][s][t] = dict(n=len(v), mean=float(gm), std=float(v.std()), pct={str(p): float(np.percentile(v, p)) for p in (0, 5, 25, 50, 75, 95, 100)},
			between_scene_eta2=float(bet), n_unique=len(set(np.round(v, 3))),
			per_scene={c: [len(x), float(np.mean(x)), float(np.std(x)), float(min(x)), float(max(x))] for c, x in sorted(by.items())})
		print(f'[labels] {s} {t}', json.dumps({k: w for k, w in R['labels'][s][t].items() if k != 'per_scene'}))
		for c, x in R['labels'][s][t]['per_scene'].items(): print(f'    {c:20s} n {x[0]:4d} mean {x[1]:7.2f} std {x[2]:6.2f} range {x[3]:.2f}..{x[4]:.2f}')
for p in sorted(glob.glob(f'{emb}/*.npz')):
	m = os.path.basename(p)[:-4]
	if m.endswith('_smoke'): continue
	E = np.load(p)
	Y = {s: np.array([[META[(s, int(i))][t] for t in T] for i in E[f'ids_{s}']]) for s in S}
	sc = np.array([META[('test', int(i))]['scene'] for i in E['ids_test']])
	X = E['Z_train'].astype(np.float64); mu, sd = X.mean(0), X.std(0) + 1e-8
	f = lambda Z: (Z.astype(np.float64) - mu) / sd
	X, Xv, Xt = f(X), f(E['Z_val']), f(E['Z_test']); ym = Y['train'].mean(0)
	best = [None] * len(T)
	for a in ALPHAS:
		W = ridge_fit(X, Y['train'] - ym, a); v = np.abs(Xv @ W + ym - Y['val']).mean(0)
		for k in range(len(T)):
			if best[k] is None or v[k] < best[k][0]: best[k] = (float(v[k]), float(a), W[:, k])
	R['models'][m] = {}
	for k, t in enumerate(T):
		y = Y['test'][:, k]; ph = Xt @ best[k][2] + ym[k]; e = np.abs(ph - y); b = np.abs(ym[k] - y)
		ps = {c: float(e[sc == c].mean()) for c in sorted(set(sc))}
		R['models'][m][t] = dict(val_mae=best[k][0], alpha=best[k][1], test_mae=float(e.mean()), scene_mean_mae=float(np.mean(list(ps.values()))), per_scene=ps,
			test_r=float(np.corrcoef(ph, y)[0, 1]), bias=float((ph - y).mean()),
			within_scene_r={c: float(np.corrcoef(ph[sc == c], y[sc == c])[0, 1]) for c in ps},
			mean_baseline_test_mae=float(b.mean()), mean_baseline_scene={c: float(b[sc == c].mean()) for c in ps}, mean_baseline_val=float(np.abs(ym[k] - Y['val'][:, k]).mean()))
		r = R['models'][m][t]
		print(f"{m:16s} {t:4s} alpha {r['alpha']:.0e} val {r['val_mae']:.3f} (mean {r['mean_baseline_val']:.3f}) TEST {r['test_mae']:.3f} (mean {r['mean_baseline_test_mae']:.3f}) scene-mean {r['scene_mean_mae']:.3f} r {r['test_r']:.2f} bias {r['bias']:+.2f}", json.dumps({c: round(v, 2) for c, v in ps.items()}), 'within-r', json.dumps({c: round(v, 2) for c, v in r['within_scene_r'].items()}), flush=True)
json.dump(R, open(out, 'w'), indent=1)
