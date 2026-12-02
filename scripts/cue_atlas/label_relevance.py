""" Cue atlas §2 (Yotam 2026-12-02 23:20): label relevance of every hand-crafted feature and family. DIAGNOSTIC ONLY:
	downstream labels never select training cues.
	Regression (spatial probes; fit spatial_train, score spatial_test; TDOA T60 DRR C50 ABS):
	  per feature: 1-D least-squares fit on train, R^2 on test (can be < 0); also |Pearson r| on test.
	  per family: standardised ridge (alpha by 5-fold CV on train, RidgeCV), test MAE vs the predict-the-train-mean MAE, test R^2.
	Classification (speech probes; fit <task>_ref, score <task>_query; SC2 / SID / ER, binaural mid):
	  per feature: eta^2 (between-class / total sum of squares) on the query set (and on ref);
	  per family: standardised logistic regression (C by 5-fold CV on ref), query accuracy vs chance (1 / n classes;
	  majority-class rate also given). Same on clean mono for the spectral families.
	NaNs imputed with the train median (fraction reported); constant features skipped.
	argv: which (spatial | speech | mono | all). Out: exp/cue_atlas/rel_<which>.json """
import json, os, sys, warnings
import numpy as np
from sklearn.linear_model import RidgeCV, LogisticRegressionCV
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')
D = '/scratch200/yotams2/SAC-SAR-SSL/exp/cue_atlas'


def load(name):
	z = np.load(f'{D}/feats_{name}.npz', allow_pickle=True)
	return z['X'], list(z['names']), list(z['families']), z['labels'], list(z['label_names'])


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


def regression():
	Xtr, names, fam, Ytr, lab = load('spatial_train'); Xte, names2, _, Yte, _ = load('spatial_test')
	assert names == names2
	Xtr, Xte, nanf = impute(Xtr, Xte)
	keep = Xtr.std(0) > 0
	out = {'labels': lab, 'n_train': len(Xtr), 'n_test': len(Xte), 'features': {}, 'families': {}}
	for j, k in enumerate(names):
		if not keep[j]:
			continue
		d = {'family': fam[j], 'nan_frac': float(nanf[j])}
		for t, L in enumerate(lab):
			a, b = np.polyfit(Xtr[:, j], Ytr[:, t], 1)
			d[f'R2_{L}'] = r2(Yte[:, t], a * Xte[:, j] + b)
			d[f'absr_{L}'] = float(abs(np.corrcoef(Xte[:, j], Yte[:, t])[0, 1]))
		out['features'][k] = d
	for F in sorted(set(fam)) + ['ALL']:
		cols = [j for j in range(len(names)) if keep[j] and (F == 'ALL' or fam[j] == F)]
		sc = StandardScaler().fit(Xtr[:, cols]); A, B = sc.transform(Xtr[:, cols]), sc.transform(Xte[:, cols])
		d = {'n_features': len(cols)}
		for t, L in enumerate(lab):
			m = RidgeCV(alphas=np.logspace(-3, 4, 15), cv=5).fit(A, Ytr[:, t]); p = m.predict(B)
			d[L] = {'R2': r2(Yte[:, t], p), 'MAE': float(np.abs(Yte[:, t] - p).mean()),
					'MAE_mean_baseline': float(np.abs(Yte[:, t] - Ytr[:, t].mean()).mean()), 'alpha': float(m.alpha_)}
		out['families'][F] = d
		print(F, len(cols), {L: (round(d[L]['R2'], 3), round(d[L]['MAE'], 4), round(d[L]['MAE_mean_baseline'], 4)) for L in lab}, flush=True)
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
		keep = Xr.std(0) > 0
		cls = np.unique(yr)
		T = {'n_ref': len(yr), 'n_query': len(yq), 'n_classes': len(cls), 'chance': 1 / len(cls),
			 'majority': float(max((yq == c).mean() for c in cls)), 'features': {}, 'families': {}}
		for j, k in enumerate(names):
			if keep[j]:
				T['features'][k] = {'family': fam[j], 'eta2_query': eta2(Xq[:, j], yq), 'eta2_ref': eta2(Xr[:, j], yr), 'nan_frac': float(nanf[j])}
		for F in sorted(set(fam)) + ['ALL']:
			cols = [j for j in range(len(names)) if keep[j] and (F == 'ALL' or fam[j] == F)]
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
