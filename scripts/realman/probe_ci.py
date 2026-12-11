"""RealMAN TDOA + distance probes with uncertainty (Yotam 12-12). Same ridge protocol as probe_tdoa.py / probe_distance.py (refit here to
keep per-clip errors; overall TDOA MAE asserted equal to probe_results.json). Scene-level bootstrap (resample the 7 test scenes with replacement,
clip-weighted MAE, 4000 draws, seed 0) -> 95 % CI of each MAE and of the 3 pre-registered rule ratios (+ share of draws passing); leave-one-scene-out
(drop each test scene) -> range. Distance is report-only.   usage: python probe_ci.py PROBE_TAR EMB_DIR OUT_JSON"""
import glob, json, os, sys
import numpy as np
from probe_tdoa import ALPHAS, ridge_fit
tar, emb, out = sys.argv[1:4]
M = {}
for l in open(tar + '.meta.jsonl'):
	if l.strip():
		m = json.loads(l); M[(m['split'], m['i'])] = m
PR = json.load(open(f'{emb}/probe_results.json'))['models']
E, scene = {}, None
for p in sorted(glob.glob(f'{emb}/*.npz')):
	n = os.path.basename(p)[:-4]
	if n.endswith('_smoke'): continue
	Z = np.load(p); E[n] = {}
	X = Z['Z_train'].astype(np.float64); mu, sd = X.mean(0), X.std(0) + 1e-8; f = lambda z: (z.astype(np.float64) - mu) / sd
	X, Xv, Xt = f(X), f(Z['Z_val']), f(Z['Z_test'])
	for t, sc in (('tdoa', 1e6), ('dist', 1.0)):
		key = 'tdoa_s' if t == 'tdoa' else 'dist'
		y = {s: np.array([M[(s, int(i))][key] for i in Z[f'ids_{s}']]) * sc for s in ('train', 'val', 'test')}
		ym = y['train'].mean(); best = None
		for a in ALPHAS:
			w = ridge_fit(X, y['train'] - ym, a); v = np.abs(Xv @ w + ym - y['val']).mean()
			if best is None or v < best[0]: best = (v, w)
		E[n][t] = np.abs(Xt @ best[1] + ym - y['test'])
		if 'mean' not in E: E['mean'] = {}
		E['mean'][t] = np.abs(ym - y['test'])
	s_ = np.array([M[('test', int(i))]['scene'] for i in Z['ids_test']])
	assert scene is None or (scene == s_).all(); scene = s_
	if n in PR: assert abs(E[n]['tdoa'].mean() - PR[n]['test_mae_us']) < 1e-6, (n, E[n]['tdoa'].mean(), PR[n]['test_mae_us'])
S = sorted(set(scene)); ix = np.array([S.index(c) for c in scene]); cnt = np.bincount(ix, minlength=len(S))
rng = np.random.default_rng(0); B = rng.integers(0, len(S), (4000, len(S)))
def boot(e):  # clip-weighted MAE for each bootstrap draw
	t = np.bincount(ix, e, minlength=len(S)); return t[B].sum(1) / cnt[B].sum(1)
def loso(e):
	t = np.bincount(ix, e, minlength=len(S)); return {S[k]: float((t.sum() - t[k]) / (cnt.sum() - cnt[k])) for k in range(len(S))}
R = {'scenes': S, 'n_per_scene': cnt.tolist(), 'models': {}, 'rules': {}}
for t in ('tdoa', 'dist'):
	for n in E:
		b = boot(E[n][t]); lo = loso(E[n][t])
		R['models'].setdefault(n, {})[t] = dict(mae=float(E[n][t].mean()), ci95=np.percentile(b, [2.5, 97.5]).tolist(), loso=lo, loso_range=[min(lo.values()), max(lo.values())])
	print(f'== {t}')
	for n in sorted(E, key=lambda n: E[n][t].mean()):
		r = R['models'][n][t]; print(f"{n:18s} {r['mae']:8.3f}  boot95 [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]  LOSO [{r['loso_range'][0]:.3f}, {r['loso_range'][1]:.3f}]", flush=True)
def rule(name, num, den, thr):
	b = num(lambda m: boot(E[m]['tdoa'])) / den(lambda m: boot(E[m]['tdoa']))
	l = {c: num(lambda m: R['models'][m]['tdoa']['loso'][c]) / den(lambda m: R['models'][m]['tdoa']['loso'][c]) for c in S}
	v = num(lambda m: E[m]['tdoa'].mean()) / den(lambda m: E[m]['tdoa'].mean())
	R['rules'][name] = dict(ratio=float(v), threshold=thr, pass_=bool(v <= thr), ci95=np.percentile(b, [2.5, 97.5]).tolist(), share_draws_pass=float((b <= thr).mean()), loso=l, loso_range=[min(l.values()), max(l.values())], loso_all_pass=bool(all(x <= thr for x in l.values())))
	r = R['rules'][name]; print(f"[rule] {name}: ratio {v:.3f} (<= {thr}) {'PASS' if r['pass_'] else 'FAIL'}; boot95 [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}], draws passing {r['share_draws_pass']:.1%}; LOSO [{r['loso_range'][0]:.3f}, {r['loso_range'][1]:.3f}] all pass {r['loso_all_pass']}", flush=True)
if 'ipd16_sac_sim2rm' in E and 'ipd16_sac_rm' in E:
	mn = lambda g: np.minimum(g('ipd16_sac_rm'), g('ipd16_sac_sim2rm'))
	rule('REAL_DATA_HELPS', mn, lambda g: g('ipd16_sac_2x'), 0.95)
	rule('REAL_ONLY_SUFFICES', lambda g: g('ipd16_sac_rm'), lambda g: g('ipd16_sac_sim2rm'), 1.05)
	rule('context_sim2rm_vs_sac2x', lambda g: g('ipd16_sac_sim2rm'), lambda g: g('ipd16_sac_2x'), 0.95)
if 'ipd16_nosac_rm_r2' in E:
	rule('SAC_HELPS_ON_REAL', lambda g: g('ipd16_sac_rm'), lambda g: g('ipd16_nosac_rm_r2'), 0.95)
json.dump(R, open(out, 'w'), indent=1)
