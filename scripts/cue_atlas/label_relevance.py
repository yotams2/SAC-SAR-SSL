""" Cue atlas §2 (Yotam 2026-12-02 23:20): label relevance of every hand-crafted feature and family. DIAGNOSTIC ONLY:
	downstream labels never select training cues.
	Regression (spatial probes; fit spatial_train, score spatial_test (20 rooms); TDOA T60 DRR C50 ABS). ALSO (Yotam 23:45)
	grouped-by-room 5-fold CV on the train subset (250 rooms; GroupKFold; family alpha by an inner grouped 5-fold CV inside
	each training fold; R^2 pooled over out-of-fold predictions, + fold mean): the label relevance used for §4.
	  per feature: 1-D least-squares fit on train, R^2 on test (can be < 0); also |Pearson r| on test.
	  per family: standardised ridge (alpha by 5-fold CV on train, RidgeCV), test MAE vs the predict-the-train-mean MAE, test R^2.
	Classification (speech probes; fit <task>_ref, score <task>_query; SC2 / SID / ER, binaural mid):
	  per feature: eta^2 (between-class / total sum of squares) on the query set (and on ref);
	  per family: standardised logistic regression (C by 5-fold CV on ref), query accuracy vs chance (1 / n classes;
	  majority-class rate also given). Same on clean mono for the spectral families.
	NaNs imputed with the train median (fraction reported); every feature winsorised at the fit part's 0.5 / 99.5
	percentiles (inside each fold for grouped CV); constant features skipped.
	argv: which (spatial | speech | mono | all). Out: exp/cue_atlas/rel_<which>.json """
import json, os, sys, warnings
import numpy as np
from sklearn.linear_model import RidgeCV, LogisticRegressionCV, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')
D = '/scratch200/yotams2/SAC-SAR-SSL/exp/cue_atlas'


def load(name):
	""" hand-crafted features + (12-03) the training-code cues tcues_<name>.npz (SAC-5, eGeMAPS-18; same clip order) """
	z = np.load(f'{D}/feats_{name}.npz', allow_pickle=True)
	X, names, fam = z['X'], list(z['names']), list(z['families'])
	if os.path.exists(f'{D}/tcues_{name}.npz'):
		t = np.load(f'{D}/tcues_{name}.npz', allow_pickle=True)
		assert [str(i) for i in t['ids']] == [str(i) for i in z['ids']], name
		tn = list(t['names'])
		X = np.hstack([X, t['X']]); names += tn
		fam += ['spatial-interaural' if k.startswith('sac5_') else 'speaker-paralinguistic' for k in tn]
	return X, names, fam, z['labels'], list(z['label_names'])


# named subsets probed next to the families (12-03): the two eGeMAPS sets (clean vs binaural) and the SAC-5 cues
SUBSETS = {'SUB:eGeMAPS-88': 'egemaps88_', 'SUB:eGeMAPS-18': 'eg18_', 'SUB:SAC-5': 'sac5_'}


def groups_of(names, fam, keep):
	out = {}
	for F in sorted(set(fam)) + ['ALL']:
		out[F] = [j for j in range(len(names)) if keep[j] and (F == 'ALL' or fam[j] == F)]
	for F, pre in SUBSETS.items():
		c = [j for j in range(len(names)) if keep[j] and names[j].startswith(pre)]
		if c:
			out[F] = c
	return out


def impute(Xtr, Xte):
	med = np.nanmedian(Xtr, 0); med = np.where(np.isfinite(med), med, 0)
	nanf = np.isnan(Xtr).mean(0)
	Xtr = np.where(np.isnan(Xtr), med, Xtr); Xte = np.where(np.isnan(Xte), med, Xte)
	return Xtr, Xte, nanf


def r2(y, p):
	return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def eta2(x, y):
	m = x.mean(); ss_t = ((x - m) ** 2).sum()
	if ss_t <= 0:
		return np.nan
	ss_b = sum(((x[y == c].mean() - m) ** 2) * (y == c).sum() for c in np.unique(y))
	return float(ss_b / ss_t)


ALPHAS = np.logspace(-3, 4, 15)


def wins(tr, *others, q=0.5):
	""" winsorise every column at the [q, 100 - q] percentiles of the FIT part (label-free; added 23:50 after eGeMAPS
		coefficient-of-variation features gave |z| ~ 3,000 outliers that broke a grouped fold) """
	lo, hi = np.percentile(tr, q, axis=0), np.percentile(tr, 100 - q, axis=0)
	return [np.clip(a, lo, hi) for a in (tr,) + others]


def rooms_of(ids):
	return np.array([os.path.basename(os.path.dirname(str(i))) for i in ids])


def grouped_family(X, y, groups, k=5):
	""" grouped k-fold over rooms; in each training fold: standardise, alpha by inner grouped 5-fold CV; out-of-fold pred """
	oof, fold_r2 = np.zeros_like(y), []
	for tr, te in GroupKFold(k).split(X, y, groups):
		Xa, Xb = wins(X[tr], X[te])
		sc = StandardScaler().fit(Xa); A, B = sc.transform(Xa), sc.transform(Xb)
		best, ba = -np.inf, None
		for a in ALPHAS:
			pr = np.zeros(len(tr))
			for itr, ite in GroupKFold(5).split(A, y[tr], groups[tr]):
				pr[ite] = Ridge(alpha=a).fit(A[itr], y[tr][itr]).predict(A[ite])
			sc_ = r2(y[tr], pr)
			if sc_ > best:
				best, ba = sc_, a
		oof[te] = Ridge(alpha=ba).fit(A, y[tr]).predict(B)
		fold_r2.append(r2(y[te], oof[te]))
	return r2(y, oof), float(np.mean(fold_r2)), float(np.abs(y - oof).mean())


def grouped_feature(x, y, groups, k=5):
	oof = np.zeros_like(y)
	for tr, te in GroupKFold(k).split(x, y, groups):
		xa, xb = wins(x[tr], x[te])
		a, b = np.polyfit(xa, y[tr], 1); oof[te] = a * xb + b
	return r2(y, oof)


def regression():
	Xtr, names, fam, Ytr, lab = load('spatial_train'); Xte, names2, _, Yte, _ = load('spatial_test')
	assert names == names2
	ids = np.load(f'{D}/feats_spatial_train.npz', allow_pickle=True)['ids']; groups = rooms_of(ids)
	Xtr, Xte, nanf = impute(Xtr, Xte)
	Xraw = Xtr.copy()  # grouped CV winsorises inside each fold
	Xtr, Xte = wins(Xtr, Xte)
	keep = Xtr.std(0) > 0
	out = {'labels': lab, 'n_train': len(Xtr), 'n_test': len(Xte), 'train_rooms': int(len(set(groups))),
		   'test_rooms': int(len(set(rooms_of(np.load(f'{D}/feats_spatial_test.npz', allow_pickle=True)['ids'])))),
		   'note': 'test = 20-room spatial test split; gcv = grouped-by-room 5-fold CV on the train subset (Yotam 23:45: the room-level relevance used in §4)',
		   'features': {}, 'families': {}}
	for j, k in enumerate(names):
		if not keep[j]:
			continue
		d = {'family': fam[j], 'nan_frac': float(nanf[j])}
		for t, L in enumerate(lab):
			a, b = np.polyfit(Xtr[:, j], Ytr[:, t], 1)
			d[f'R2_{L}'] = r2(Yte[:, t], a * Xte[:, j] + b)
			d[f'absr_{L}'] = float(abs(np.corrcoef(Xte[:, j], Yte[:, t])[0, 1]))
			d[f'gcvR2_{L}'] = grouped_feature(Xraw[:, j], Ytr[:, t], groups)
		out['features'][k] = d
	for F, cols in groups_of(names, fam, keep).items():
		sc = StandardScaler().fit(Xtr[:, cols]); A, B = sc.transform(Xtr[:, cols]), sc.transform(Xte[:, cols])
		d = {'n_features': len(cols)}
		for t, L in enumerate(lab):
			m = RidgeCV(alphas=np.logspace(-3, 4, 15), cv=5).fit(A, Ytr[:, t]); p = m.predict(B)
			d[L] = {'R2': r2(Yte[:, t], p), 'MAE': float(np.abs(Yte[:, t] - p).mean()),
					'MAE_mean_baseline': float(np.abs(Yte[:, t] - Ytr[:, t].mean()).mean()), 'alpha': float(m.alpha_)}
			g, gm, gmae = grouped_family(Xraw[:, cols], Ytr[:, t], groups)
			d[L].update({'gcvR2': g, 'gcvR2_foldmean': gm, 'gcvMAE': gmae, 'gcvMAE_mean_baseline': float(np.abs(Ytr[:, t] - Ytr[:, t].mean()).mean())})
		out['families'][F] = d
		print(F, len(cols), 'test R2 / grouped-CV R2:', {L: (round(d[L]['R2'], 3), round(d[L]['gcvR2'], 3)) for L in lab}, flush=True)
	return out


def classification(prefix):
	out = {}
	for task in ('sc2', 'sid', 'iemocap'):
		if not os.path.exists(f'{D}/feats_{prefix}_{task}_ref.npz'):
			continue
		Xr, names, fam, yr, _ = load(f'{prefix}_{task}_ref'); Xq, names2, _, yq, _ = load(f'{prefix}_{task}_query')
		assert names == names2
		yr, yq = np.asarray(yr).astype(str), np.asarray(yq).astype(str)
		Xr, Xq, nanf = impute(Xr, Xq)
		Xr, Xq = wins(Xr, Xq)
		keep = Xr.std(0) > 0
		cls = np.unique(yr)
		T = {'n_ref': len(yr), 'n_query': len(yq), 'n_classes': len(cls), 'chance': 1 / len(cls),
			 'majority': float(max((yq == c).mean() for c in cls)), 'features': {}, 'families': {}}
		for j, k in enumerate(names):
			if keep[j]:
				T['features'][k] = {'family': fam[j], 'eta2_query': eta2(Xq[:, j], yq), 'eta2_ref': eta2(Xr[:, j], yr), 'nan_frac': float(nanf[j])}
		for F, cols in groups_of(names, fam, keep).items():
			sc = StandardScaler().fit(Xr[:, cols])
			m = LogisticRegressionCV(Cs=np.logspace(-3, 2, 8), cv=5, max_iter=3000).fit(sc.transform(Xr[:, cols]), yr)
			acc = float((m.predict(sc.transform(Xq[:, cols])) == yq).mean())
			T['families'][F] = {'n_features': len(cols), 'acc': acc, 'C': float(np.ravel(m.C_)[0])}
			print(prefix, task, F, len(cols), f'acc {acc:.3f} (chance {1 / len(cls):.3f})', flush=True)
		out[task] = T
	return out


if __name__ == '__main__':
	w = sys.argv[1] if len(sys.argv) > 1 else 'all'
	for which, fn in (('spatial', regression), ('speech', lambda: classification('speech')), ('mono', lambda: classification('mono'))):
		if w in (which, 'all'):
			r = fn(); json.dump(r, open(f'{D}/rel_{which}.json', 'w'), indent=1)
			print(f'[saved] rel_{which}.json', flush=True)
