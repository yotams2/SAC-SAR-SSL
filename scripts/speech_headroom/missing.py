""" Speech headroom MISSINGNESS follow-up (Yotam 2026-12-07 10:05; decisions b145257). For the BEST block of
	<base>_<task>_full.json (largest Δacc, full-dim base): add one binary missing indicator per block feature whose NaN
	fraction on ref is > 10 % (indicator = isnan before median imputation, ref and query), and compare
	Δacc(base ⊕ block ⊕ indicators) with Δacc(base ⊕ block). Everything else exactly as headroom.py 'full' (NaN -> ref
	median, winsorise the concatenation at ref 0.5 / 99.5 pct, standardise, LogisticRegressionCV Cs logspace(-3, 2, 8),
	cv 5, max_iter 3000). base ⊕ block is refitted here (deterministic; checked against the stored value).
	Context: indicators alone, and the η² of each indicator with the class on query.
	argv: base (c2 | gramt) task (sc2 | sid | iemocap). Out: exp/speech_headroom/<base>_<task>_missing.json """
import json, os, sys, time, warnings
import numpy as np
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.expanduser('~/SAC-SAR-SSL/scripts/cue_atlas'))
from label_relevance import wins, impute, eta2, D  # noqa: E402
OUT = '/scratch200/yotams2/SAC-SAR-SSL/exp/speech_headroom'
FAMS = ['speaker-paralinguistic', 'content-ish', 'room', 'level-noise', 'spatial-interaural']
BLOCKS = FAMS + ['eGeMAPS-88', 'eGeMAPS-18', 'ALL-226']
THR = 0.10
SMOKE = os.environ.get('SMOKE') == '1'  # smoke: best block read from the _pca json, tiny CV, _smoke output
base, task = sys.argv[1:3]
t00 = time.time()


def lr(A, ya, B, yb):
	sc = StandardScaler().fit(A)
	m = LogisticRegressionCV(Cs=np.logspace(-3, 2, 3 if SMOKE else 8), cv=2 if SMOKE else 5, max_iter=200 if SMOKE else 3000, n_jobs=-1).fit(sc.transform(A), ya)
	p = m.predict(sc.transform(B))
	return float((p == yb).mean()) * 100, float(balanced_accuracy_score(yb, p)) * 100, m


full = json.load(open(f'{OUT}/{base}_{task}_' + ('pca' if SMOKE else 'full') + '.json'))
best = max(BLOCKS, key=lambda B: full['blocks'][B]['dacc'])
# ---- data (as headroom.py)
z = {p: np.load(f'{D}/feats_speech_{task}_{p}.npz', allow_pickle=True) for p in ('ref', 'query')}
y = {p: np.asarray(z[p]['labels']).astype(str) for p in z}
names = [str(n) for n in z['ref']['names']]; fam = [str(f) for f in z['ref']['families']]
F = {}
for p in z:
	t = np.load(f'{D}/tcues_speech_{task}_{p}.npz', allow_pickle=True)
	assert [str(i) for i in t['ids']] == [str(i) for i in z[p]['ids']]
	tn = [str(n) for n in t['names']]; ei = [j for j, n in enumerate(tn) if n.startswith('eg18_')]
	if p == 'ref':
		eg_names = [tn[j] for j in ei]
	F[p] = np.hstack([z[p]['X'].astype(np.float64), t['X'][:, ei].astype(np.float64)])
allnames = names + eg_names
M = {p: np.isnan(F[p]) for p in F}  # before imputation
F['ref'], F['query'], nanf = impute(F['ref'], F['query'])
fr, _ = wins(F['ref'], F['query']); keep = fr.std(0) > 0
cols = []
for j, n in enumerate(allnames):
	if not keep[j]:
		continue
	if best == 'ALL-226':
		ok = j < 226
	elif best == 'eGeMAPS-88':
		ok = j < 226 and n.startswith('egemaps88_')
	elif best == 'eGeMAPS-18':
		ok = n.startswith('eg18_')
	else:
		ok = j < 226 and fam[j] == best
	if ok:
		cols.append(j)
assert len(cols) == full['block_sizes'][best], (len(cols), full['block_sizes'][best])
mi = [j for j in cols if M['ref'][:, j].mean() > THR and M['ref'][:, j].mean() < 1]
I = {p: M[p][:, mi].astype(np.float64) for p in M}
print(f'[data] {base} {task}: best block {best} ({len(cols)} feat, stored Δ {full["blocks"][best]["dacc"]:+.1f}); '
	  f'{len(mi)} indicators (> {THR:.0%} NaN on ref)', flush=True)
res = {'base': base, 'task': task, 'best_block': best, 'n_block': len(cols), 'threshold': THR, 'n_indicators': len(mi),
	   'indicators': [{'name': allnames[j], 'nan_ref': float(M['ref'][:, j].mean()), 'nan_query': float(M['query'][:, j].mean()),
					   'eta2_query': eta2(I['query'][:, k], y['query']) if I['query'][:, k].std() > 0 else None}
					  for k, j in enumerate(mi)],
	   'all_features_over_thr': [[allnames[j], 'eGeMAPS-18' if j >= 226 else fam[j], float(M['ref'][:, j].mean())]
								 for j in range(len(allnames)) if M['ref'][:, j].mean() > THR]}
if not mi:
	res.update({'note': 'no block feature above the threshold: indicators cannot change Δ', 'dacc_block': full['blocks'][best]['dacc'],
				'dacc_block_ind': full['blocks'][best]['dacc'], 'change': 0.0})
else:
	if base == 'c2':
		E = {p: np.load(f'{D}/pemb_c2_' + ('' if task == 'sc2' else 'rowcat_') + f'speech_{task}_{p}.npy').astype(np.float64) for p in z}
	else:
		E = {p: np.load(f'{D}/pemb_gramt_speech_{task}_{p}.npy').astype(np.float64) for p in z}
		k = E['ref'].std(0) > 0; E = {p: E[p][:, k] for p in E}
	acc_base = full['acc_base']
	Ar, Aq = wins(np.hstack([E['ref'], F['ref'][:, cols]]), np.hstack([E['query'], F['query'][:, cols]]))
	f0 = lr(Ar, y['ref'], Aq, y['query'])
	print(f'[base+block] acc {f0[0]:.1f} (stored {full["blocks"][best]["acc"]:.1f}) ({time.time() - t00:.0f}s)', flush=True)
	Ar, Aq = wins(np.hstack([E['ref'], F['ref'][:, cols], I['ref']]), np.hstack([E['query'], F['query'][:, cols], I['query']]))
	f1 = lr(Ar, y['ref'], Aq, y['query'])
	nb = E['ref'].shape[1] + len(cols)
	c = np.linalg.norm(np.atleast_2d(f1[2].coef_)[:, nb:], axis=0); o = np.argsort(-c)[:10]
	print(f'[base+block+ind] acc {f1[0]:.1f} ({time.time() - t00:.0f}s)', flush=True)
	ia = lr(I['ref'], y['ref'], I['query'], y['query'])
	res.update({'acc_base': acc_base, 'acc_block': f0[0], 'acc_block_stored': full['blocks'][best]['acc'],
				'acc_block_ind': f1[0], 'dacc_block': f0[0] - acc_base, 'dacc_block_ind': f1[0] - acc_base,
				'dbacc_block': f0[1] - full['bacc_base'], 'dbacc_block_ind': f1[1] - full['bacc_base'],
				'change': f1[0] - f0[0], 'acc_indicators_alone': ia[0],
				'top_indicators': [[allnames[mi[j]], float(c[j])] for j in o]})
	print(f'[result] Δ block {f0[0] - acc_base:+.1f} → with indicators {f1[0] - acc_base:+.1f} (change {f1[0] - f0[0]:+.1f}); '
		  f'indicators alone {ia[0]:.1f}', flush=True)
json.dump(res, open(f'{OUT}/{base}_{task}_missing' + ('_smoke' if SMOKE else '') + '.json', 'w'), indent=1)
print(f'[saved] {base}_{task}_missing{"_smoke" if SMOKE else ""}.json ({time.time() - t00:.0f}s)', flush=True)
