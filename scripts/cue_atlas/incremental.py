""" Incremental-relevance check (Yotam 2026-12-03 08:43, pre-registered): does "relevant AND not already learned" predict
	SAC's per-task gain?  dR2(task) = R2(label | base emb (+) cues) - R2(label | base emb).
	Spatial: base = ipd16_nosac pooled embedding (pemb_ipd16_nosac_spatial_train.npy), cues = SAC-5 as trained
	  (tcues_spatial_train.npz sac5_*: ipd16_sac normalisation + clamp); atlas spatial-probe TRAIN subset (4,000 clips,
	  250 rooms); grouped-by-room 5-fold CV, ridge with alpha by inner grouped 5-fold CV, both blocks standardised (inside
	  each fold; label_relevance.grouped_family); R2 pooled over out-of-fold predictions. TDOA / T60 / DRR / C50 / ABS.
	Readout (Yotam 12-03 08:47): PRIMARY base embedding = each probe's own readout (SC2: mean over all patches; SID / ER:
	  the 8 frequency-row means concatenated, pemb_c2_rowcat_*; spatial: the downstream's token='all' mean = the mean
	  here); mean pooling as a SECONDARY column for SID / ER. The verdict uses the primary readout.
	Speech: base = C2 pooled embedding (pemb_c2[_rowcat]_speech_<task>_{ref,query}.npy), cues = eGeMAPS-18 as trained
	  (tcues eg18_*: eg18_stats normalisation + clamp); fit on ref, score on query; standardised; logistic regression
	  with C by 5-fold CV on ref (label_relevance's settings); d accuracy in points (ER: balanced accuracy as context).
	Per single cue: base (+) each SAC-5 cue; base (+) each eGeMAPS-18 group. Novelty (1 - held-out R2 from the
	ipd16_nosac pretraining-clip embeddings) of gcc_lag and sac5_coherence_high from label_free.json.
	Verdict: PREDICTS = (a) dR2(TDOA) largest of the 5 AND >= 2x the next largest, AND (b) d accuracy <= 1.5 points on
	each of SC2 / SID / ER; PARTIAL = one; FAILS = neither. Context: Spearman(dR2, relative SAC gain) over 5 tasks.
	Out: exp/cue_atlas/incremental.json, incremental.md """
import json, os, sys, time, warnings
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from label_relevance import grouped_family, rooms_of, wins, D  # noqa: E402
SPAT = ['TDOA', 'T60', 'DRR', 'C50', 'ABS']
GAIN = {'TDOA': 46, 'T60': 8, 'DRR': -1, 'C50': 7, 'ABS': -2}  # -(relative MAE change nosac -> sac, %), 30 ep (Yotam 08:43)
EG = json.load(open('/scratch200/yotams2/SAC-SAR-SSL/exp/eg18_cues/eg18_stats.json'))['groups']
t00 = time.time()


def tc(name):
	t = np.load(f'{D}/tcues_{name}.npz', allow_pickle=True)
	return t['X'], [str(n) for n in t['names']], [str(i) for i in t['ids']]


def spatial():
	z = np.load(f'{D}/feats_spatial_train.npz', allow_pickle=True)
	Y, ids, lab = z['labels'].astype(float), [str(i) for i in z['ids']], list(z['label_names'])
	assert lab == SPAT
	groups = rooms_of(ids)
	E = np.load(f'{D}/pemb_ipd16_nosac_spatial_train.npy').astype(np.float64)
	X, nm, tids = tc('spatial_train'); assert tids == ids
	ci = [j for j, n in enumerate(nm) if n.startswith('sac5_')]; C = X[:, ci]; cn = [nm[j] for j in ci]
	out = {}
	for t, L in enumerate(SPAT):
		y = Y[:, t]
		b = grouped_family(E, y, groups)[0]
		f = grouped_family(np.hstack([E, C]), y, groups)[0]
		c = grouped_family(C, y, groups)[0]
		d = {'R2_base': b, 'R2_base_cues': f, 'dR2': f - b, 'R2_cues_only': c, 'per_cue': {}}
		for j, n in enumerate(cn):
			d['per_cue'][n] = grouped_family(np.hstack([E, C[:, [j]]]), y, groups)[0] - b
		out[L] = d
		print(f'[spatial] {L}: base {b:.3f} base+SAC5 {f:.3f} dR2 {f - b:+.4f} cues-only {c:.3f} per cue ' +
			  ' '.join(f'{k[5:]} {v:+.4f}' for k, v in d['per_cue'].items()) + f' ({time.time() - t00:.0f}s)', flush=True)
	return out


def logit(A, ya, B, yb):
	A, B = wins(A, B)
	sc = StandardScaler().fit(A)
	m = LogisticRegressionCV(Cs=np.logspace(-3, 2, 8), cv=5, max_iter=3000, n_jobs=-1).fit(sc.transform(A), ya)
	p = m.predict(sc.transform(B))
	return float((p == yb).mean()) * 100, float(balanced_accuracy_score(yb, p)) * 100


def speech():
	out = {}
	for task, L in (('sc2', 'SC2'), ('sid', 'SID'), ('iemocap', 'ER')):
		zz = {p: np.load(f'{D}/feats_speech_{task}_{p}.npz', allow_pickle=True) for p in ('ref', 'query')}
		y = {p: np.asarray(zz[p]['labels']).astype(str) for p in zz}
		C = {}
		for p in zz:
			X, nm, tids = tc(f'speech_{task}_{p}'); assert tids == [str(i) for i in zz[p]['ids']]
			C[p] = X[:, [j for j, n in enumerate(nm) if n.startswith('eg18_')]]; cn = [n for n in nm if n.startswith('eg18_')]
		readouts = {'primary': 'mean' if task == 'sc2' else 'rowcat'}
		if task != 'sc2':
			readouts['secondary'] = 'mean'
		out[L] = {}
		for role, ro in readouts.items():
			E = {p: np.load(f'{D}/pemb_c2_' + ('rowcat_' if ro == 'rowcat' else '') + f'speech_{task}_{p}.npy').astype(np.float64) for p in zz}
			b = logit(E['ref'], y['ref'], E['query'], y['query'])
			f = logit(np.hstack([E['ref'], C['ref']]), y['ref'], np.hstack([E['query'], C['query']]), y['query'])
			d = {'readout': ro, 'dim': int(E['ref'].shape[1]), 'acc_base': b[0], 'acc_base_cues': f[0], 'dacc': f[0] - b[0],
				 'bacc_base': b[1], 'bacc_base_cues': f[1], 'dbacc': f[1] - b[1], 'per_group': {}}
			for g in EG:
				cols = [j for j, n in enumerate(cn) if n.startswith(f'eg18_{g}_')]
				r = logit(np.hstack([E['ref'], C['ref'][:, cols]]), y['ref'], np.hstack([E['query'], C['query'][:, cols]]), y['query'])
				d['per_group'][g] = r[0] - b[0]
			out[L][role] = d
			print(f'[speech] {L} {role} ({ro}, {d["dim"]}-d): base {b[0]:.1f} base+eg18 {f[0]:.1f} dacc {f[0] - b[0]:+.1f} (balanced {f[1] - b[1]:+.1f}) per group ' +
				  ' '.join(f'{k} {v:+.1f}' for k, v in d['per_group'].items()) + f' ({time.time() - t00:.0f}s)', flush=True)
	return out


S, P = spatial(), speech()
lf = json.load(open(f'{D}/label_free.json'))['features']
nov = {k: {'novelty': lf[k]['novelty_spatial'], 'r2_ipd16_nosac': lf[k]['r2_ipd16_nosac']} for k in ('gcc_lag', 'sac5_coherence_high', 'sac5_tdoa')}
dr = {L: S[L]['dR2'] for L in SPAT}
order = sorted(SPAT, key=lambda L: -dr[L]); nxt = dr[order[1]] if order[0] == 'TDOA' else dr[order[0]]
a = order[0] == 'TDOA' and dr['TDOA'] >= 2 * dr[order[1]]
bpass = all(P[L]['primary']['dacc'] <= 1.5 for L in P)
verdict = 'PREDICTS' if a and bpass else ('PARTIAL' if a or bpass else 'FAILS')
rho = float(spearmanr([dr[L] for L in SPAT], [GAIN[L] for L in SPAT]).correlation)
R = {'spatial': S, 'speech': P, 'novelty': nov, 'a': bool(a), 'b': bool(bpass), 'verdict': verdict, 'spearman_dR2_gain': rho,
	 'ratio_tdoa_to_next': (dr['TDOA'] / dr[order[1]] if order[0] == 'TDOA' and dr[order[1]] > 0 else None)}
json.dump(R, open(f'{D}/incremental.json', 'w'), indent=1)

f3 = lambda x: f'{x:+.3f}'
md = ['| task | R² base (ipd16_nosac) | R² base ⊕ SAC-5 | **ΔR²** | SAC-5 alone | ' + ' | '.join(f'Δ {k[5:]}' for k in S['TDOA']['per_cue']) + ' | observed SAC gain |',
	  '|---|---|---|---|---|' + '---|' * len(S['TDOA']['per_cue']) + '---|']
for L in SPAT:
	d = S[L]
	md.append(f"| {L} | {d['R2_base']:.3f} | {d['R2_base_cues']:.3f} | **{f3(d['dR2'])}** | {d['R2_cues_only']:.3f} | " +
			  ' | '.join(f3(v) for v in d['per_cue'].values()) + f" | MAE {-GAIN[L]:+d} % |")
md += ['', '| task | readout | acc base (C2) | acc base ⊕ eGeMAPS-18 | **Δacc (pts)** | Δ balanced acc | ' + ' | '.join(f'Δ {g}' for g in EG) + ' |',
	   '|---|---|---|---|---|---|' + '---|' * len(EG)]
for L, dd in P.items():
	for role, d in dd.items():
		lab = f"{d['readout']} ({d['dim']}-d){', PRIMARY' if role == 'primary' else ', secondary'}"
		dv = f"**{d['dacc']:+.1f}**" if role == 'primary' else f"{d['dacc']:+.1f}"
		md.append(f"| {L} | {lab} | {d['acc_base']:.1f} | {d['acc_base_cues']:.1f} | {dv} | {d['dbacc']:+.1f} | " + ' | '.join(f'{v:+.1f}' for v in d['per_group'].values()) + ' |')
md += ['', 'Novelty under ipd16_nosac (pretraining clips; 1 − held-out R²): ' + ', '.join(f"{k} {v['novelty']:.2f} (R² {v['r2_ipd16_nosac']:.2f})" for k, v in nov.items()) + '.', '',
	   'Spatial readout: the spatial probes\' own readout (token=\'all\' mean over all real patches of the single 65,792-sample window) IS the mean pooling, so primary = secondary there.', '',
	   f"(a) ΔR² order: {' > '.join(f'{L} {f3(dr[L])}' for L in order)} → {'PASS' if a else 'FAIL'}; (b) Δacc ≤ 1.5 on all three → {'PASS' if bpass else 'FAIL'}. "
	   f"**Verdict: {verdict}.** Context: Spearman(ΔR², SAC gain) over the 5 spatial tasks = {rho:+.2f} (n = 5)."]
open(f'{D}/incremental.md', 'w').write('\n'.join(md))
print('\n'.join(md))
print(f'[done] {time.time() - t00:.0f}s', flush=True)
