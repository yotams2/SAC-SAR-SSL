""" Speech headroom (Yotam 2026-12-07 09:35, pre-registered; decisions 0a6c451): do hand-crafted clip-level features add
	linearly readable information about SC2 / SID / ER beyond (a) C2 and (b) GRAM-T?
	Method = the 12-03 incremental check (cue_atlas/incremental.py speech part): atlas binaural-mid speech-probe draws,
	fit on ref, score on query; logistic regression, C by 5-fold CV on ref (LogisticRegressionCV Cs logspace(-3, 2, 8),
	max_iter 3000); winsorise at the ref 0.5 / 99.5 percentiles + standardise (atlas); NaNs -> ref median (atlas).
	Bases (probe readouts): C2 = specobj_c2 s1, SC2 mean (768-d; pemb_c2_speech_*), SID / ER 8-row concat (6,144-d;
	  pemb_c2_rowcat_speech_*); GRAM-T binaural-frame = its speech-probe readout for all three (6,144-d;
	  pemb_gramt_speech_*; zero-variance columns on ref dropped).
	Blocks (from feats_speech_<task>_*.npz = the 226 atlas features, + tcues eg18_* = eGeMAPS-18 as trained):
	  the 5 atlas families (speaker-paralinguistic, content-ish, room, level-noise, spatial-interaural; families
	  partition the 226, eGeMAPS-18 not included), eGeMAPS-88 (egemaps88_*), eGeMAPS-18 (as trained), ALL-226.
	Variants (argv[3]):
	  full  : acc(base), acc(base (+) block) per block; Δ = difference (points). The 12-03 code path exactly
	          (winsorise + standardise the concatenation).
	  pca   : base winsorised + standardised on ref, PCA-256 fitted on ref (label-free), block winsorised, concatenation
	          standardised; same logistic regression.
	  alone : each block alone (base-independent; run once per task).
	Feature contribution: per block column, the L2 norm over classes of the standardised logistic coefficient in the
	base (+) block fit (top 15 stored). Out: exp/speech_headroom/<base>_<task>_<variant>.json
	argv: base (c2 | gramt) task (sc2 | sid | iemocap) variant (full | pca | alone). env SMOKE=1: tiny settings. """
import json, os, sys, time, warnings
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.expanduser('~/SAC-SAR-SSL/scripts/cue_atlas'))
from label_relevance import wins, impute, D  # noqa: E402
OUT = '/scratch200/yotams2/SAC-SAR-SSL/exp/speech_headroom'
SMOKE = os.environ.get('SMOKE') == '1'
CS, CV, MAXIT, NPCA = (np.logspace(-3, 2, 3), 2, 200, 32) if SMOKE else (np.logspace(-3, 2, 8), 5, 3000, 256)
FAMS = ['speaker-paralinguistic', 'content-ish', 'room', 'level-noise', 'spatial-interaural']
BLOCKS = FAMS + ['eGeMAPS-88', 'eGeMAPS-18', 'ALL-226']
base, task, variant = sys.argv[1:4]
assert base in ('c2', 'gramt') and task in ('sc2', 'sid', 'iemocap') and variant in ('full', 'pca', 'alone')
t00 = time.time()


def lr(A, ya, B, yb):
	""" standardise on A; logistic regression with C by CV on A; -> (acc %, balanced acc %, model) """
	sc = StandardScaler().fit(A)
	m = LogisticRegressionCV(Cs=CS, cv=CV, max_iter=MAXIT, n_jobs=-1).fit(sc.transform(A), ya)
	p = m.predict(sc.transform(B))
	return float((p == yb).mean()) * 100, float(balanced_accuracy_score(yb, p)) * 100, m


def coef_top(m, names, start, k=15):
	""" L2 norm over classes of the standardised coefficients of columns start: (the block) """
	c = np.linalg.norm(np.atleast_2d(m.coef_)[:, start:], axis=0)
	o = np.argsort(-c)[:k]
	return {'top': [[names[j], float(c[j])] for j in o], 'block_norm': float(np.linalg.norm(c)),
			'base_norm': float(np.linalg.norm(np.atleast_2d(m.coef_)[:, :start])), 'C': float(np.ravel(m.C_)[0])}


# ---- data
z = {p: np.load(f'{D}/feats_speech_{task}_{p}.npz', allow_pickle=True) for p in ('ref', 'query')}
y = {p: np.asarray(z[p]['labels']).astype(str) for p in z}
ids = {p: [str(i) for i in z[p]['ids']] for p in z}
names = [str(n) for n in z['ref']['names']]; fam = [str(f) for f in z['ref']['families']]
assert names == [str(n) for n in z['query']['names']] and len(names) == 226, len(names)
F = {}
for p in z:
	t = np.load(f'{D}/tcues_speech_{task}_{p}.npz', allow_pickle=True)
	assert [str(i) for i in t['ids']] == ids[p]
	tn = [str(n) for n in t['names']]; ei = [j for j, n in enumerate(tn) if n.startswith('eg18_')]
	if p == 'ref':
		eg_names = [tn[j] for j in ei]
	assert [tn[j] for j in ei] == eg_names
	F[p] = np.hstack([z[p]['X'].astype(np.float64), t['X'][:, ei].astype(np.float64)])
allnames = names + eg_names
F['ref'], F['query'], nanf = impute(F['ref'], F['query'])
fr, _ = wins(F['ref'], F['query'])
keep = fr.std(0) > 0
cols = {B: [] for B in BLOCKS}
for j, n in enumerate(allnames):
	if not keep[j]:
		continue
	if j < 226:
		cols['ALL-226'].append(j); cols[fam[j]].append(j)
		if n.startswith('egemaps88_'):
			cols['eGeMAPS-88'].append(j)
	elif n.startswith('eg18_'):
		cols['eGeMAPS-18'].append(j)
ncol = {B: len(c) for B, c in cols.items()}
print(f'[data] {task}: ref {len(y["ref"])} query {len(y["query"])} classes {len(set(y["ref"]))}; block sizes {ncol}; '
	  f'dropped constant {int((~keep).sum())}; NaN frac max {nanf.max():.3f}', flush=True)
assert ncol['eGeMAPS-18'] == 18 and ncol['eGeMAPS-88'] >= 80 and sum(ncol[f] for f in FAMS) == ncol['ALL-226']
blocks = ['eGeMAPS-18'] if SMOKE else BLOCKS

E = None
if variant != 'alone':
	if base == 'c2':
		ro = 'mean' if task == 'sc2' else 'rowcat'
		E = {p: np.load(f'{D}/pemb_c2_' + ('rowcat_' if ro == 'rowcat' else '') + f'speech_{task}_{p}.npy').astype(np.float64) for p in z}
	else:
		ro = 'gramt last layer, mean over real time tokens, 8 x 768'
		E = {p: np.load(f'{D}/pemb_gramt_speech_{task}_{p}.npy').astype(np.float64) for p in z}
		k = E['ref'].std(0) > 0; E = {p: E[p][:, k] for p in E}
	assert all(len(E[p]) == len(y[p]) for p in z)
	print(f'[base] {base} readout {ro}, dim {E["ref"].shape[1]}', flush=True)

res = {'base': base, 'task': task, 'variant': variant, 'smoke': SMOKE, 'n_ref': len(y['ref']), 'n_query': len(y['query']),
	   'n_classes': int(len(set(y['ref']))), 'block_sizes': ncol, 'blocks': {}}

if variant == 'alone':
	for B in blocks:
		Br, Bq = wins(F['ref'][:, cols[B]], F['query'][:, cols[B]])
		a, ba, m = lr(Br, y['ref'], Bq, y['query'])
		res['blocks'][B] = {'acc': a, 'bacc': ba}
		print(f'[alone] {B} ({ncol[B]}): acc {a:.1f} bal {ba:.1f} ({time.time() - t00:.0f}s)', flush=True)
elif variant == 'full':
	# 12-03 path: winsorise the concatenation on ref, standardise, fit
	Ar, Aq = wins(E['ref'], E['query'])
	b = lr(Ar, y['ref'], Aq, y['query'])
	res.update({'readout': ro, 'dim': int(E['ref'].shape[1]), 'acc_base': b[0], 'bacc_base': b[1], 'C_base': float(np.ravel(b[2].C_)[0])})
	print(f'[base] acc {b[0]:.1f} bal {b[1]:.1f} C {res["C_base"]:.3g} ({time.time() - t00:.0f}s)', flush=True)
	for B in blocks:
		Ar, Aq = wins(np.hstack([E['ref'], F['ref'][:, cols[B]]]), np.hstack([E['query'], F['query'][:, cols[B]]]))
		f = lr(Ar, y['ref'], Aq, y['query'])
		res['blocks'][B] = {'acc': f[0], 'bacc': f[1], 'dacc': f[0] - b[0], 'dbacc': f[1] - b[1],
							**coef_top(f[2], [allnames[j] for j in cols[B]], E['ref'].shape[1])}
		print(f'[{B}] ({ncol[B]}) acc {f[0]:.1f} Δ {f[0] - b[0]:+.1f} (bal {f[1] - b[1]:+.1f}) top3 '
			  + ', '.join(f'{n} {v:.2f}' for n, v in res['blocks'][B]['top'][:3]) + f' ({time.time() - t00:.0f}s)', flush=True)
else:  # pca
	Er, Eq = wins(E['ref'], E['query'])
	s = StandardScaler().fit(Er); Er, Eq = s.transform(Er), s.transform(Eq)
	pc = PCA(NPCA, svd_solver='randomized', random_state=0).fit(Er)
	Pr, Pq = pc.transform(Er), pc.transform(Eq)
	b = lr(Pr, y['ref'], Pq, y['query'])
	res.update({'readout': ro, 'dim': int(E['ref'].shape[1]), 'n_pca': NPCA, 'pca_var': float(pc.explained_variance_ratio_.sum()),
				'acc_base': b[0], 'bacc_base': b[1], 'C_base': float(np.ravel(b[2].C_)[0])})
	print(f'[base PCA-{NPCA}] var {res["pca_var"]:.3f} acc {b[0]:.1f} bal {b[1]:.1f} ({time.time() - t00:.0f}s)', flush=True)
	for B in blocks:
		Br, Bq = wins(F['ref'][:, cols[B]], F['query'][:, cols[B]])
		f = lr(np.hstack([Pr, Br]), y['ref'], np.hstack([Pq, Bq]), y['query'])
		res['blocks'][B] = {'acc': f[0], 'bacc': f[1], 'dacc': f[0] - b[0], 'dbacc': f[1] - b[1],
							**coef_top(f[2], [allnames[j] for j in cols[B]], NPCA)}
		print(f'[{B}] ({ncol[B]}) acc {f[0]:.1f} Δ {f[0] - b[0]:+.1f} (bal {f[1] - b[1]:+.1f}) ({time.time() - t00:.0f}s)', flush=True)

os.makedirs(OUT, exist_ok=True)
fn = f'{OUT}/{base}_{task}_{variant}' + ('_smoke' if SMOKE else '') + '.json'
json.dump(res, open(fn, 'w'), indent=1)
print(f'[saved] {fn} ({time.time() - t00:.0f}s)', flush=True)
