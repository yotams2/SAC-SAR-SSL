""" Headroom across bases (Yotam 2026-12-07 ~23:10; pre-registered decisions.md 23:15) step 2: dR2 of SAC-5 beyond the
	Interspeech SAR-SSL spatial embeddings, EXACTLY gramt_incremental.py's method (label_relevance.grouped_family: grouped-by-room
	5-fold CV, in-fold winsorise + standardise, ridge alpha by inner grouped 5-fold CV over logspace(-3, 4, 15), R2 pooled over
	out-of-fold predictions; + the PCA-256 check, which at D = 256 is an in-fold whitening rotation), SAC-5 as trained for
	ipd16 (tcues_spatial_train.npz sac5_*). Bases: sarssl_ccsr (CCSR-only, 02041034; PRIMARY) and sarssl_ccsrsac (CCSR + SAC,
	02010901). Also: R2(CCSR + SAC emb) vs R2(CCSR-only emb (+) SAC-5) per task, and the other bases' numbers side by side.
	Prediction (Yotam): dR2 beyond CCSR-only >= 0.05 on TDOA, T60, DRR and C50 each -> CONFIRMED / REFUTED per task.
	Out: exp/cue_atlas/sarssl_incremental.json """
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
PRED_TASKS = ['TDOA', 'T60', 'DRR', 'C50']
BASES = {'sarssl_ccsr': 'CCSR-only (RunAI 02041034)', 'sarssl_ccsrsac': 'CCSR + SAC (RunAI 02010901)'}
t00 = time.time()


def pca_feats(A, B, ne, nc=256):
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
		inner = [(itr, ite, *pca_feats(A[itr], A[ite], ne, min(256, ne))) for itr, ite in GroupKFold(5).split(A, y[tr], groups[tr])]
		for a in ALPHAS:
			pr = np.zeros(len(tr))
			for itr, ite, Ai, Bi in inner:
				pr[ite] = Ridge(alpha=a).fit(Ai, y[tr][itr]).predict(Bi)
			s_ = r2(y[tr], pr)
			if s_ > best:
				best, ba = s_, a
		A2, B2 = pca_feats(A, B, ne, min(256, ne))
		oof[te] = Ridge(alpha=ba).fit(A2, y[tr]).predict(B2)
	return r2(y, oof)


z = np.load(f'{D}/feats_spatial_train.npz', allow_pickle=True)
Y, ids, lab = z['labels'].astype(float), [str(i) for i in z['ids']], list(z['label_names'])
assert lab == SPAT
groups = rooms_of(ids)
t = np.load(f'{D}/tcues_spatial_train.npz', allow_pickle=True)
X, nm, tids = t['X'], [str(n) for n in t['names']], [str(i) for i in t['ids']]
assert tids == ids
ci = [j for j, n in enumerate(nm) if n.startswith('sac5_')]; C = X[:, ci]; cn = [nm[j] for j in ci]
others = {'ipd16_nosac': json.load(open(f'{D}/incremental.json')), 'gramt_bf': json.load(open(f'{D}/gramt_incremental.json'))['tasks'],
		  'pinnanet': json.load(open(f'{D}/pinnanet_incremental.json'))['tasks']}
others['ipd16_nosac'] = others['ipd16_nosac'].get('spatial', others['ipd16_nosac'])
out = {'n': len(ids), 'rooms': int(len(set(groups))), 'cues': cn, 'bases': {}, 'others': {}}
for tag, desc in BASES.items():
	E = np.load(f'{D}/pemb_{tag}_spatial_train.npy').astype(np.float64)
	assert len(E) == len(ids)
	E = E[:, E.std(0) > 0]
	print(f'[data] {tag} = {desc}: {len(ids)} clips, {len(set(groups))} rooms, dim {E.shape[1]}, cues {cn}', flush=True)
	res = {'desc': desc, 'emb_dim': int(E.shape[1]), 'tasks': {}}
	for ti, L in enumerate(SPAT):
		y = Y[:, ti]
		b = grouped_family(E, y, groups)[0]
		f = grouped_family(np.hstack([E, C]), y, groups)[0]
		d = {'R2_base': b, 'R2_base_cues': f, 'dR2': f - b, 'per_cue': {}}
		for j, n in enumerate(cn):
			d['per_cue'][n] = grouped_family(np.hstack([E, C[:, [j]]]), y, groups)[0] - b
		bp = grouped_family_pca(E, y, groups, E.shape[1]); fp = grouped_family_pca(np.hstack([E, C]), y, groups, E.shape[1])
		d['pca256'] = {'R2_base': bp, 'R2_base_cues': fp, 'dR2': fp - bp}
		res['tasks'][L] = d
		print(f'[{tag} {L}] base {b:.3f} +SAC5 {f:.3f} dR2 {f - b:+.4f} | PCA base {bp:.3f} +SAC5 {fp:.3f} dR2 {fp - bp:+.4f} | per cue '
			  + ' '.join(f'{k[5:]} {v:+.4f}' for k, v in d['per_cue'].items()) + f' ({time.time() - t00:.0f}s)', flush=True)
	out['bases'][tag] = res
for k, v in others.items():
	out['others'][k] = {L: {'R2_base': v[L]['R2_base'], 'R2_base_cues': v[L]['R2_base_cues'], 'dR2': v[L]['dR2']} for L in SPAT}
cc, cs = out['bases']['sarssl_ccsr']['tasks'], out['bases']['sarssl_ccsrsac']['tasks']
out['sac_training'] = {L: {'R2_ccsr': cc[L]['R2_base'], 'R2_ccsrsac': cs[L]['R2_base'], 'R2_ccsr_plus_cues': cc[L]['R2_base_cues'],
						   'sac_raised_R2': cs[L]['R2_base'] > cc[L]['R2_base'],
						   'ccsrsac_exceeds_ccsr_plus_cues': cs[L]['R2_base'] > cc[L]['R2_base_cues']} for L in SPAT}
out['prediction'] = {L: ('CONFIRMED' if cc[L]['dR2'] >= 0.05 else 'REFUTED') for L in PRED_TASKS}
json.dump(out, open(f'{D}/sarssl_incremental.json', 'w'), indent=1)
for L in SPAT:
	s = out['sac_training'][L]
	print(f'[{L}] R2 CCSR {s["R2_ccsr"]:.3f} | CCSR+SAC {s["R2_ccsrsac"]:.3f} | CCSR (+) SAC-5 {s["R2_ccsr_plus_cues"]:.3f} | '
		  f'dR2 beyond CCSR {cc[L]["dR2"]:+.4f}, beyond CCSR+SAC {cs[L]["dR2"]:+.4f} | ipd16_nosac {out["others"]["ipd16_nosac"][L]["dR2"]:+.4f} '
		  f'GRAM-T {out["others"]["gramt_bf"][L]["dR2"]:+.4f} PinnaNet {out["others"]["pinnanet"][L]["dR2"]:+.4f}', flush=True)
print('[prediction] ' + ', '.join(f'{L} {v}' for L, v in out['prediction'].items()), flush=True)
