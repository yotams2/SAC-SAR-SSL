""" Cue atlas §3 (Yotam 2026-12-02 23:20; novelty rule 12-03 00:11): LABEL-FREE scores of every feature on the 4,000-clip
	1x pretraining subsample (pretrain4k; hand-crafted features.py + the training-code cues of train_cues.py).
	No downstream label is read here.
	ICC        one-way ICC(1) over the two ~2-s halves (pretrain4k_h1 / _h2): (MSB - MSW) / (MSB + MSW)
	           = between-clip variance / total variance. Values NaN-imputed and winsorised at the pooled halves'
	           0.5 / 99.5 percentiles.
	novelty    1 - held-out R^2 of the feature (whole clip, imputed, winsorised, standardised) from a pooled embedding
	           (emb_<model>.npy, standardised): 5-fold KFold (shuffled, seed 0); ridge with alpha per target by efficient
	           LOO (RidgeCV, alphas 1e-2..1e5) inside each training fold; R^2 pooled over out-of-fold predictions;
	           clipped to [0, 1]. MATCHING base encoder (Yotam 00:11): spatial-interaural + room -> ipd16_nosac;
	           speaker-paralinguistic + content-ish -> C2; level-noise -> both reported, ipd16_nosac for the spatial
	           task family and C2 for the speech task family.
	redundancy max |Pearson r| with any other feature (whole clip).
	combined   max(ICC, 0) x novelty (pre-registered); combined_spatial / combined_speech differ only for level-noise.
	extra      eta^2 of the WSJ0 speaker (src_idx in the clip's 1x info) per feature, whole clip (diagnostic only).
	Out: exp/cue_atlas/label_free.json """
import json, os, pickle, sys, warnings
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from label_relevance import load, eta2, D  # noqa: E402
INFO = '/scratch200/yotams2/SAC-SAR-SSL/exp/_diag/simu_pretrain_clip_info.pkl'
BASE = {'spatial-interaural': ('ipd16_nosac', 'ipd16_nosac'), 'room': ('ipd16_nosac', 'ipd16_nosac'),
		'speaker-paralinguistic': ('c2', 'c2'), 'content-ish': ('c2', 'c2'), 'level-noise': ('ipd16_nosac', 'c2')}  # (spatial, speech)


def clean(X, ref=None):
	ref = X if ref is None else ref
	med = np.nanmedian(ref, 0); med = np.where(np.isfinite(med), med, 0)
	X = np.where(np.isfinite(X), X, med)
	r = np.where(np.isfinite(ref), ref, med)
	return np.clip(X, np.percentile(r, 0.5, axis=0), np.percentile(r, 99.5, axis=0))


def icc1(a, b):
	n = len(a); m = (a + b) / 2; g = m.mean()
	msb = 2 * ((m - g) ** 2).sum() / (n - 1)
	msw = (((a - m) ** 2) + ((b - m) ** 2)).sum() / n
	return float((msb - msw) / (msb + msw)) if msb + msw > 0 else np.nan


def heldout_r2(E, Y, k=5):
	E = (E - E.mean(0)) / (E.std(0) + 1e-8)
	Y = (Y - Y.mean(0)) / (Y.std(0) + 1e-12)
	oof = np.zeros_like(Y)
	for tr, te in KFold(k, shuffle=True, random_state=0).split(E):
		oof[te] = RidgeCV(alphas=np.logspace(-2, 5, 15), alpha_per_target=True).fit(E[tr], Y[tr]).predict(E[te])
	return 1 - ((Y - oof) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)


def main():
	X, names, fam, _, _ = load('pretrain4k')
	H1, n1, _, _, _ = load('pretrain4k_h1'); H2, n2, _, _, _ = load('pretrain4k_h2')
	assert names == n1 == n2
	Xc = clean(X)
	both = np.vstack([H1, H2]); H1c, H2c = clean(H1, both), clean(H2, both)
	keep = (Xc.std(0) > 0) & (H1c.std(0) > 0) & (H2c.std(0) > 0)
	print(f'[lf] {len(names)} features, {int(keep.sum())} non-constant', flush=True)
	icc = np.array([icc1(H1c[:, j], H2c[:, j]) if keep[j] else np.nan for j in range(len(names))])
	R2 = {}
	for key in ('ipd16_nosac', 'c2'):
		E = np.load(f'{D}/emb_{key}.npy').astype(np.float64)
		assert len(E) == len(Xc)
		r = np.full(len(names), np.nan); r[keep] = heldout_r2(E, Xc[:, keep]); R2[key] = r
		print(f'[lf] {key}: median held-out R2 {np.nanmedian(r):.3f}', flush=True)
	kj = np.flatnonzero(keep)
	Z = (Xc[:, kj] - Xc[:, kj].mean(0)) / Xc[:, kj].std(0)
	C = np.abs(Z.T @ Z / len(Z)); np.fill_diagonal(C, 0)
	red = dict(zip(kj, C.max(1))); arg = dict(zip(kj, kj[C.argmax(1)]))
	clipnum = np.load(f'{D}/tcues_pretrain4k.npz', allow_pickle=True)['clipnum']
	st = pickle.load(open(INFO, 'rb'))['pretrain']
	spk_of = {int(i): int(np.ravel(c['src_idx'])[0]) for i, c in st}
	spk = np.array([spk_of[int(c)] for c in clipnum])
	print(f'[lf] WSJ0 speakers in pretrain4k: {len(set(spk))}', flush=True)
	out = {'n_clips': len(Xc), 'n_speakers': int(len(set(spk))), 'base_encoder': BASE, 'features': {}}
	for j in kj:
		k, f = names[j], fam[j]
		nov = {key: float(np.clip(1 - R2[key][j], 0, 1)) for key in R2}
		bs, bp = BASE[f]
		ic = float(icc[j])
		out['features'][k] = {'family': f, 'icc': ic, 'r2_ipd16_nosac': float(R2['ipd16_nosac'][j]), 'r2_c2': float(R2['c2'][j]),
							  'novelty_spatial': nov[bs], 'novelty_speech': nov[bp],
							  'combined_spatial': max(ic, 0) * nov[bs], 'combined_speech': max(ic, 0) * nov[bp],
							  'redundancy': float(red[j]), 'redundant_with': names[arg[j]], 'eta2_speaker': eta2(Xc[:, j], spk)}
	json.dump(out, open(f'{D}/label_free.json', 'w'), indent=1)
	for tf in ('spatial', 'speech'):
		print(f'[lf] top 12 by combined_{tf}:', flush=True)
		for k, v in sorted(out['features'].items(), key=lambda kv: -kv[1][f'combined_{tf}'])[:12]:
			print(f"  {k:40s} {v['family']:24s} ICC {v['icc']:.3f} nov {v['novelty_' + tf]:.3f} comb {v['combined_' + tf]:.3f}", flush=True)
	print('[saved] label_free.json', flush=True)


if __name__ == '__main__':
	main()
