"""RealMAN frozen ridge probes with uncertainty (Yotam 12-12). Targets: TDOA (us; rules), distance (m) and DRR (dB; if
/scratch200/yotams2/realman/drr/drr_labels.json exists) - distance / DRR report-only. Same protocol as probe_tdoa.py (standardise on train,
alpha 10^-3..10^5 by val MAE, test = 7 held-out scenes); clips without a label are dropped for that target only. Scene bootstrap
(resample the 7 test scenes, clip-weighted MAE, 4000 draws, seed 0) -> 95 % CI; leave-one-scene-out (no refit) -> range.
Rules (TDOA): the 12-09 rules, + SAC_HELPS_ON_REAL_CLIPPED (decisions 12-12) and context ratios; extra ratios: argv NAME=num/den.
usage: python probe_ci.py PROBE_TAR EMB_DIR OUT_JSON [NAME=num/den ...]"""
import glob, json, os, sys
import numpy as np
from probe_tdoa import ALPHAS, ridge_fit
tar, emb, out = sys.argv[1:4]
EXTRA = [a.split('=') for a in sys.argv[4:]]
M = {}
for l in open(tar + '.meta.jsonl'):
	if l.strip():
		m = json.loads(l); M[(m['split'], m['i'])] = m
DRR = '/scratch200/yotams2/realman/drr/drr_labels.json'
drr = json.load(open(DRR)) if os.path.exists(DRR) else None
def label(t, m):
	if t == 'tdoa': return m['tdoa_s'] * 1e6
	if t == 'dist': return m['dist']
	v = drr.get(m['stem']) if drr else None
	return np.nan if v is None else v
TG = ['tdoa', 'dist'] + (['drr'] if drr else [])
PRp = f'{emb}/probe_results.json'
PR = json.load(open(PRp))['models'] if os.path.exists(PRp) else {}
E, scene, NL = {}, None, {}
for p in sorted(glob.glob(f'{emb}/*.npz')):
	n = os.path.basename(p)[:-4]
	if n.endswith('_smoke'): continue
	Z = np.load(p); E[n] = {}
	X0 = Z['Z_train'].astype(np.float64)
	for t in TG:
		y = {s: np.array([label(t, M[(s, int(i))]) for i in Z[f'ids_{s}']], dtype=np.float64) for s in ('train', 'val', 'test')}
		k = {s: np.isfinite(y[s]) for s in y}
		X = X0[k['train']]; mu, sd = X.mean(0), X.std(0) + 1e-8; f = lambda z: (z.astype(np.float64) - mu) / sd
		X, Xv, Xt = f(X), f(Z['Z_val'][k['val']]), f(Z['Z_test'])
		ym = y['train'][k['train']].mean(); best = None
		for a in ALPHAS:
			w = ridge_fit(X, y['train'][k['train']] - ym, a); v = np.abs(Xv @ w + ym - y['val'][k['val']]).mean()
			if best is None or v < best[0]: best = (v, w, a)
		E[n][t] = np.abs(Xt @ best[1] + ym - y['test']); E.setdefault('mean', {})[t] = np.abs(ym - y['test'])
		NL[t] = {s: int(k[s].sum()) for s in k}
		E[n][t + '_alpha'] = float(best[2])
	s_ = np.array([M[('test', int(i))]['scene'] for i in Z['ids_test']])
	assert scene is None or (scene == s_).all(); scene = s_
	if n in PR: assert abs(E[n]['tdoa'].mean() - PR[n]['test_mae_us']) < 1e-6, (n, E[n]['tdoa'].mean(), PR[n]['test_mae_us'])
S = sorted(set(scene)); ix = np.array([S.index(c) for c in scene])
B = np.random.default_rng(0).integers(0, len(S), (4000, len(S)))
def tot(e):
	m = np.isfinite(e); return np.bincount(ix[m], e[m], minlength=len(S)), np.bincount(ix[m], minlength=len(S)).astype(float)
def boot(e):
	t, c = tot(e); return t[B].sum(1) / c[B].sum(1)
def loso(e):
	t, c = tot(e); return {S[k]: float((t.sum() - t[k]) / (c.sum() - c[k])) for k in range(len(S))}
R = {'scenes': S, 'n_labelled': NL, 'models': {}, 'rules': {}}
for t in TG:
	for n in E:
		e = E[n][t]; b = boot(e); lo = loso(e)
		R['models'].setdefault(n, {})[t] = dict(mae=float(np.nanmean(e)), ci95=np.percentile(b, [2.5, 97.5]).tolist(), loso=lo, loso_range=[min(lo.values()), max(lo.values())],
			alpha=E[n].get(t + '_alpha'), per_scene={c: float(np.nanmean(e[scene == c])) for c in S})
	print(f'== {t} (labelled train / val / test: {NL[t]})')
	for n in sorted(E, key=lambda n: np.nanmean(E[n][t])):
		r = R['models'][n][t]; print(f"{n:18s}  {r['mae']:8.3f}  boot95 [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]  LOSO [{r['loso_range'][0]:.3f}, {r['loso_range'][1]:.3f}]", flush=True)
def rule(name, num, den, thr, t='tdoa'):
	if not all(m in E for m in num + den): return
	g = lambda ms, h: np.minimum.reduce([h(m) for m in ms])
	b = g(num, lambda m: boot(E[m][t])) / g(den, lambda m: boot(E[m][t]))
	l = {c: g(num, lambda m: R['models'][m][t]['loso'][c]) / g(den, lambda m: R['models'][m][t]['loso'][c]) for c in S}
	v = g(num, lambda m: np.nanmean(E[m][t])) / g(den, lambda m: np.nanmean(E[m][t]))
	R['rules'][name] = dict(target=t, num=num, den=den, ratio=float(v), threshold=thr, pass_=bool(v <= thr), ci95=np.percentile(b, [2.5, 97.5]).tolist(),
		share_draws_pass=float((b <= thr).mean()), loso=l, loso_range=[min(l.values()), max(l.values())], loso_all_pass=bool(all(x <= thr for x in l.values())))
	r = R['rules'][name]; print(f"[rule] {name}: ratio {v:.3f} (<= {thr}) {'PASS' if r['pass_'] else 'FAIL'}; boot95 [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}], draws passing {r['share_draws_pass']:.1%}; LOSO [{r['loso_range'][0]:.3f}, {r['loso_range'][1]:.3f}] all pass {r['loso_all_pass']}", flush=True)
rule('REAL_DATA_HELPS', ['ipd16_sac_rm', 'ipd16_sac_sim2rm'], ['ipd16_sac_2x'], 0.95)
rule('REAL_ONLY_SUFFICES', ['ipd16_sac_rm'], ['ipd16_sac_sim2rm'], 1.05)
rule('SAC_HELPS_ON_REAL_CLIPPED', ['ipd16_sac_rm_clip'], ['ipd16_nosac_rm_clip'], 0.95)
rule('context_sac_rm_clip_vs_sac_rm', ['ipd16_sac_rm_clip'], ['ipd16_sac_rm'], 1.0)
rule('context_sim2rm_vs_sac2x', ['ipd16_sac_sim2rm'], ['ipd16_sac_2x'], 0.95)
for name, nd in EXTRA:
	a, b = nd.split('/')
	for t in TG: rule(f'{name}_{t}', [a], [b], 0.95, t)
json.dump(R, open(out, 'w'), indent=1)
