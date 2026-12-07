""" GRAM-T headroom check (Yotam 2026-12-05 17:15, pre-registered) step 2: dR2(task) = R2(label | GRAM-T emb (+) SAC-5)
	- R2(label | GRAM-T emb), EXACTLY incremental.py's spatial method (label_relevance.grouped_family: grouped-by-room
	5-fold CV, in-fold winsorise + standardise, ridge alpha by inner grouped 5-fold CV over logspace(-3, 4, 15), R2 pooled
	over out-of-fold predictions), on the atlas spatial-probe TRAIN subset (4,000 clips, 250 rooms); SAC-5 as trained
	(tcues_spatial_train.npz sac5_*: ipd16 normalisation + clamp). Base = pemb_gramt_spatial_train.npy (6,144-d).
	Check (D very high): the same with the GRAM-T block reduced to 256 PCA components fitted INSIDE each training fold
	(and inside each inner fold) after the in-fold standardisation; cues appended after PCA.
	Side by side: the ipd16_nosac numbers from incremental.json (12-03).
	Reading: HEADROOM = dR2(TDOA) >= 0.10 OR dR2 >= 0.05 on any other task; NO HEADROOM = dR2 < 0.02 on all five; else SMALL.
	Out: exp/cue_atlas/gramt_incremental.json """
import json, os, sys, time, warnings
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from label_relevance import grouped_family, rooms_of, wins, r2, ALPHAS, D  # noqa: E402
SPAT = ['TDOA', 'T60', 'DRR', 'C50', 'ABS']
t00 = time.time()


def pca_feats(A, B, ne, nc=256):
	""" A/B standardised train/test; PCA on the first ne (embedding) columns fitted on A only; cues kept; re-standardise """
	p = PCA(nc, svd_solver='randomized', random_state=0).fit(A[:, :ne])
	A2 = np.hstack([p.transform(A[:, :ne]), A[:, ne:]]); B2 = np.hstack([p.transform(B[:, :ne]), B[:, ne:]])
	s = StandardScaler().fit(A2)
	return s.transform(A2), s.transform(B2)


def grouped_family_pca(X, y, groups, ne, k=5):
	oof = np.zeros_like(y)
	for tr, te in GroupKFold(k).split(X, y, groups):
		Xa, Xb = wins(X[tr], X[te])
		sc = StandardScaler().fit(Xa); A, B = sc.transform(Xa), sc.transform(Xb)
		best, ba = -np.inf, None
		inner = [(itr, ite, *pca_feats(A[itr], A[ite], ne)) for itr, ite in GroupKFold(5).split(A, y[tr], groups[tr])]
		for a in ALPHAS:
			pr = np.zeros(len(tr))
			for itr, ite, Ai, Bi in inner:
				pr[ite] = Ridge(alpha=a).fit(Ai, y[tr][itr]).predict(Bi)
			s_ = r2(y[tr], pr)
			if s_ > best:
				best, ba = s_, a
		A2, B2 = pca_feats(A, B, ne)
		oof[te] = Ridge(alpha=ba).fit(A2, y[tr]).predict(B2)
	return r2(y, oof)


z = np.load(f'{D}/feats_spatial_train.npz', allow_pickle=True)
Y, ids, lab = z['labels'].astype(float), [str(i) for i in z['ids']], list(z['label_names'])
assert lab == SPAT
groups = rooms_of(ids)
# INC_TAG (PinnaNet test, Yotam 12-07): base = pemb_<TAG>_spatial_train.npy, out <TAG>_incremental.json; default = GRAM-T
TAG = os.environ.get('INC_TAG', 'gramt')
E = np.load(f'{D}/pemb_{TAG}_spatial_train.npy').astype(np.float64)
E = E[:, E.std(0) > 0]
t = np.load(f'{D}/tcues_spatial_train.npz', allow_pickle=True)
X, nm, tids = t['X'], [str(n) for n in t['names']], [str(i) for i in t['ids']]
assert tids == ids and len(E) == len(ids)
ci = [j for j, n in enumerate(nm) if n.startswith('sac5_')]; C = X[:, ci]; cn = [nm[j] for j in ci]
prev = json.load(open(f'{D}/incremental.json'))
prev = prev.get('spatial', prev)
gr = json.load(open(f'{D}/gramt_incremental.json'))['tasks'] if TAG != 'gramt' else None
print(f'[data] {len(ids)} clips, {len(set(groups))} rooms, GRAM-T dim {E.shape[1]}, cues {cn}', flush=True)
out = {'n': len(ids), 'rooms': int(len(set(groups))), 'emb_dim': int(E.shape[1]), 'tasks': {}}
for ti, L in enumerate(SPAT):
	y = Y[:, ti]
	b = grouped_family(E, y, groups)[0]
	f = grouped_family(np.hstack([E, C]), y, groups)[0]
	d = {'R2_base': b, 'R2_base_cues': f, 'dR2': f - b, 'per_cue': {}}
	for j, n in enumerate(cn):
		d['per_cue'][n] = grouped_family(np.hstack([E, C[:, [j]]]), y, groups)[0] - b
	bp = grouped_family_pca(E, y, groups, E.shape[1]); fp = grouped_family_pca(np.hstack([E, C]), y, groups, E.shape[1])
	d['pca256'] = {'R2_base': bp, 'R2_base_cues': fp, 'dR2': fp - bp}
	d['ipd16_nosac'] = {k: prev[L][k] for k in ('R2_base', 'R2_base_cues', 'dR2', 'per_cue')}
	if gr is not None:
		d['gramt_bf'] = {k: gr[L][k] for k in ('R2_base', 'R2_base_cues', 'dR2', 'pca256')}
	out['tasks'][L] = d
	print(f'[{L}] GRAM-T base {b:.3f} +SAC5 {f:.3f} dR2 {f - b:+.4f} | PCA256 base {bp:.3f} +SAC5 {fp:.3f} dR2 {fp - bp:+.4f} | '
		  f'per cue ' + ' '.join(f'{k[5:]} {v:+.4f}' for k, v in d['per_cue'].items()) +
		  f' | ipd16_nosac dR2 {prev[L]["dR2"]:+.4f} ({time.time() - t00:.0f}s)', flush=True)
dr = {L: out['tasks'][L]['dR2'] for L in SPAT}
if dr['TDOA'] >= 0.10 or any(dr[L] >= 0.05 for L in SPAT if L != 'TDOA'):
	v = 'HEADROOM'
elif all(dr[L] < 0.02 for L in SPAT):
	v = 'NO HEADROOM'
else:
	v = 'SMALL HEADROOM'
out['verdict'] = v
if TAG != 'gramt':  # PinnaNet reading (pre-registered 12-07 16:40): TDOA, full-dim base primary
	t = dr['TDOA']
	out['verdict_1207'] = 'STRONG HEADROOM' if t >= 0.10 else ('WEAK HEADROOM' if t >= 0.02 else 'NO HEADROOM')
	print(f"[verdict 12-07] {out['verdict_1207']} (dR2 TDOA {t:+.4f}; base R2 TDOA {out['tasks']['TDOA']['R2_base']:.3f} vs GRAM-T {gr['TDOA']['R2_base']:.3f})", flush=True)
json.dump(out, open(f'{D}/{TAG}_incremental.json', 'w'), indent=1)
print(f'[verdict] {v} (dR2 ' + ', '.join(f'{L} {dr[L]:+.4f}' for L in SPAT) + ')', flush=True)
