""" BMLD statistics + pre-registered readout (decisions 2026-12-07 15:40). CPU, numpy only.
	Per model and cell: mean BMLD, bootstrap 95 % CI (2,000), sign-flip permutation p (5,000), BH-FDR q 0.05 across
	the model's 42 cells. PRIMARY score per trial = mean BMLD over the 6 frequencies at SNR -14 dB (the paper's
	headline SNR); trials are paired across models (identical stimuli), so differences use a paired bootstrap.
	Prediction P-B1 (SAC > no-SAC at matched data): CONFIRMED if the 95 % CI of (sac - nosac) > 0 at 1x AND 2x;
	REFUTED if < 0 at both; else INCONCLUSIVE. P-B2 (ours > GRAM-T): CONFIRMED if (ipd16_sac - gramt_bf) and
	(ipd16_sac_2x - gramt_bf) CIs both > 0; REFUTED if both < 0; else INCONCLUSIVE.
	Sanity (GRAM-T reproduction, paper Table 1, 500 Hz): REPRODUCED if gramt_bt at -14 dB is within 1.05-3.15 dB
	(+2.1 +- 50 %) AND |BMLD| <= 1.5 dB at -4 and 0 dB; else NOT REPRODUCED (reported, run continues).
"""
import json, os, sys
import numpy as np

OUT = '/scratch200/yotams2/SAC-SAR-SSL/exp/external_benchmarks/bmld'
MODELS = ['ipd16_nosac', 'ipd16_sac', 'ipd16_nosac_2x', 'ipd16_sac_2x', 'ipd16_random', 'gramt_bf', 'gramt_bt', 'pinnanet']  # pinnanet = context row only (12-07 16:25), not in P-B1 / P-B2
rng = np.random.default_rng(0)


def boot_ci(x, n=2000):
	m = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
	return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def signflip_p(x, n=5000):
	obs = abs(x.mean()); s = rng.choice([-1.0, 1.0], size=(n, len(x)))
	return float((np.abs((s * x).mean(1)) >= obs).mean() * (1 - 1 / (n + 1)) + 1 / (n + 1))


def bh(p, q=0.05):
	p = np.asarray(p); o = np.argsort(p); k = np.arange(1, len(p) + 1)
	ok = p[o] <= q * k / len(p); sig = np.zeros(len(p), bool)
	if ok.any():
		sig[o[:np.max(np.nonzero(ok)[0]) + 1]] = True
	return sig


R, prim = {}, {}
for m in MODELS:
	f = f'{OUT}/bmld_trials_{m}.npz'
	if not os.path.exists(f):
		print(f'missing {m}'); continue
	d = np.load(f); B = d['bmld']; freqs, snrs = list(d['freqs']), list(d['snrs'])
	cells, ps = [], []
	for i, fr in enumerate(freqs):
		for j, sn in enumerate(snrs):
			x = B[i, j]; lo, hi = boot_ci(x); p = signflip_p(x)
			cells.append({'f': int(fr), 'snr': int(sn), 'mean': float(x.mean()), 'ci': [lo, hi], 'p': p}); ps.append(p)
	for c, s in zip(cells, bh(ps)):
		c['sig_fdr'] = bool(s and (c['ci'][0] > 0 or c['ci'][1] < 0))
	prim[m] = B[:, snrs.index(-14)].mean(0)
	R[m] = {'cells': cells, 'primary_mean': float(prim[m].mean()), 'primary_ci': boot_ci(prim[m]),
			'n_sig': int(sum(c['sig_fdr'] for c in cells)), 'n_cells': len(cells)}
	print(f"{m:16s} primary (-14 dB, mean 6 f) {R[m]['primary_mean']:+.2f} dB CI {R[m]['primary_ci'][0]:+.2f}..{R[m]['primary_ci'][1]:+.2f}; "
		  f"sig cells {R[m]['n_sig']}/{len(cells)}; 500 Hz -14/-4/0: " +
		  ' / '.join(f"{c['mean']:+.2f}" for c in cells if c['f'] == 500 and c['snr'] in (-14, -4, 0)))


def diff(a, b):
	if a not in prim or b not in prim:
		return None
	x = prim[a] - prim[b]; return {'mean': float(x.mean()), 'ci': boot_ci(x)}


def verdict(ds):
	if any(d is None for d in ds):
		return 'INCOMPLETE'
	if all(d['ci'][0] > 0 for d in ds):
		return 'CONFIRMED'
	if all(d['ci'][1] < 0 for d in ds):
		return 'REFUTED'
	return 'INCONCLUSIVE'


D = {'sac-nosac_1x': diff('ipd16_sac', 'ipd16_nosac'), 'sac-nosac_2x': diff('ipd16_sac_2x', 'ipd16_nosac_2x'),
	 'sac-gramt_bf': diff('ipd16_sac', 'gramt_bf'), 'sac2x-gramt_bf': diff('ipd16_sac_2x', 'gramt_bf')}
V = {'P-B1 SAC > no-SAC': verdict([D['sac-nosac_1x'], D['sac-nosac_2x']]),
	 'P-B2 ours(SAC) > GRAM-T': verdict([D['sac-gramt_bf'], D['sac2x-gramt_bf']])}
if 'gramt_bt' in R:
	c = {c_['snr']: c_['mean'] for c_ in R['gramt_bt']['cells'] if c_['f'] == 500}
	V['sanity GRAM-T (binaural-time) reproduction'] = ('REPRODUCED' if 1.05 <= c[-14] <= 3.15 and abs(c[-4]) <= 1.5 and abs(c[0]) <= 1.5
														else 'NOT REPRODUCED') + f' (500 Hz -14/-4/0: {c[-14]:+.2f}/{c[-4]:+.2f}/{c[0]:+.2f}; paper +2.1/+0.5/+0.3)'
for k, v in D.items():
	if v: print(f'  {k:16s} {v["mean"]:+.2f} dB CI {v["ci"][0]:+.2f}..{v["ci"][1]:+.2f}')
for k, v in V.items():
	print(f'VERDICT {k}: {v}')
json.dump({'models': R, 'diffs': D, 'verdicts': V}, open(f'{OUT}/bmld_stats.json', 'w'), indent=1)
