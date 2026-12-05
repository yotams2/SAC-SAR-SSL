"""§1 inventory (metric vs steps per recipe family) and §3 val-loss -> probe link (Spearman within family), training-length
analysis (Yotam 12-05). CPU only, reads existing logs + results; rerun after the §4 eval-only reads land.
  /scratch200/yotams2/venvs/sac/bin/python inventory_link.py
Probe numbers: results/<TASK>/<label>__<job>/summary.json (newest job; lineareval mean) and speech jsonl files
(results/probe_speech or sac-ssamba/exp/_probes; keys sc2/linear_acc, sid/linear_acc, emo/linear_ua). Values not stored in
either place for older rows are transcribed from RUNS.md (marked 'reg').
"""
import glob, json, os
import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = '/a/home/cc/students/enginer/yotams2/SAC-SAR-SSL-results/results'
EXP = '/scratch200/yotams2/SAC-SAR-SSL/exp'
PROBES = ['/scratch200/yotams2/sac-ssamba/exp/_probes', f'{R}/probe_speech']
OUT = os.path.dirname(os.path.abspath(__file__))
SPAT = ['TDOA', 'T60', 'DRR', 'C50', 'ABS']
SPEECH = ['SC2', 'SID', 'ER']

# clip seconds per sample (4.112-s crops for every SAC-SAR-SSL pretraining set used here)
CLIP_S = 4.112
# point = (family, name, run dir, epoch to read the val loss at, spatial label, speech probe file, speech model substring,
#          clips in the training set, data tag, registry fallbacks {metric: value})
P = [
	# ssamba spatial, ipd16, unpaired-4s v1 (+ LS 2x half); constant LR 4e-4 (plateau never fired)
	('ipd16', 'nosac ep10', 'ssamba_pretrain/ipd16_nosac', 10, 'pre_nosac_ep10', 'ipd16_nosac_ep10_probe', 'epoch10', 50000, '1x', {}),
	('ipd16', 'nosac ep30', 'ssamba_pretrain/ipd16_nosac', 30, 'pre_nosac_final', None, None, 50000, '1x', {'SC2': 19.1, 'SID': 15.7, 'ER': 49.5}),
	('ipd16', 'sac ep10', 'ssamba_pretrain/ipd16_sac', 10, 'pre_sac_ep10', 'ipd16_sac_ep10_probe', 'epoch10', 50000, '1x', {}),
	('ipd16', 'sac ep30', 'ssamba_pretrain/ipd16_sac', 30, 'pre_sac_final', None, None, 50000, '1x', {'SC2': 19.4, 'SID': 13.0, 'ER': 51.3}),
	('ipd16', 'sacshuf ep10', 'ssamba_pretrain/ipd16_sacshuf', 10, 'sacshuf_ep10', 'ipd16_sacshuf_ep10_probe', 'epoch10', 50000, '1x', {}),
	('ipd16', 'sacshuf ep30', 'ssamba_pretrain/ipd16_sacshuf', 30, 'sacshuf_final', 'ipd16_sacshuf_probe', 'final', 50000, '1x', {}),
	('ipd16', 'nosac_2x ep15', 'ssamba_pretrain/ipd16_nosac_2x', 15, 'nosac2x_final', 'ipd16_nosac_2x_probe', 'final', 100000, '2x', {}),
	('ipd16', 'sac_2x ep15', 'ssamba_pretrain/ipd16_sac_2x', 15, 'sac2x_final', 'ipd16_sac_2x_probe', 'final', 100000, '2x', {}),
	# ipd3 (interaural only), constant LR
	('ipd3', 'sac ep10', 'ssamba_pretrain/ipd3_sac', 10, 'ia_sac_ep10', 'ipd3_sac_ep10_probe', 'epoch10', 50000, '1x', {}),
	('ipd3', 'sac ep30', 'ssamba_pretrain/ipd3_sac', 30, 'ia_sac_final', 'ipd3_sac_probe', 'ipd3_sac/encoder_final', 50000, '1x', {}),
	('ipd3', 'nosac ep10', 'ssamba_pretrain/ipd3_nosac', 10, 'ia_nosac_ep10', 'ipd3_nosac_ep10_probe', 'epoch10', 50000, '1x', {}),
	('ipd3', 'nosac ep30', 'ssamba_pretrain/ipd3_nosac', 30, 'ia_nosac_final', 'ipd3_nosac_probe', 'ipd3_nosac/encoder_final', 50000, '1x', {}),
	# joint Pilot C, paired v2, cosine over nepoch (10-ep run = its own full schedule; C30 ep10/20 = mid-schedule)
	('C', 'C 10ep', 'joint_pretrain/pilotC_v2r', 10, 'jointCv2r_spat', 'jointCv2r_spec_probe', None, 48000, 'paired v2', {'ER': 54.1}),
	('C', 'C30 ep10', 'joint_pretrain/pilotC30_v2r', 10, 'jointC30v2r_ep10_spat', 'jointC30v2r_ep10_spec_probe', None, 48000, 'paired v2', {}),
	('C', 'C30 ep20', 'joint_pretrain/pilotC30_v2r', 20, 'jointC30v2r_ep20_spat', 'jointC30v2r_ep20_spec_probe', None, 48000, 'paired v2', {}),
	('C', 'C30 ep30', 'joint_pretrain/pilotC30_v2r', 30, 'jointC30v2r_spat', 'jointC30v2r_spec_probe', None, 48000, 'paired v2', {'ER': 55.9}),
	# joint V1b-A'-noanc, paired v2, cosine
	('V1bA-noanc', 's1 10ep', 'joint_pretrain/pilotc_v1bA_noanc_l01', 10, 'jointcv1bAnoancl01_spat', 'jointcv1bAnoancl01_spec_probe', None, 48000, 'paired v2', {'ER': 56.5}),
	('V1bA-noanc', 's2 10ep', 'joint_pretrain/pilotc_v1bA_noanc_l01_s2', 10, 'jointcv1bAnoancl01s2_spat', 'jointcv1bAnoancl01s2_spec_probe', None, 48000, 'paired v2', {}),
	('V1bA-noanc', 's1 30ep best(ep27)', 'joint_pretrain/pilotc_v1bA30noanc_l01_s1', 27, 'jointcv1bA30noancl01s1_best_spat', 'jointcv1bA30noancl01s1_best_spec_probe', None, 48000, 'paired v2', {}),
	('V1bA-noanc', 's1 30ep', 'joint_pretrain/pilotc_v1bA30noanc_l01_s1', 30, 'jointcv1bA30noancl01s1_spat', 'jointcv1bA30noancl01s1_spec_probe', None, 48000, 'paired v2', {'ER': 55.3}),
	('V1bA-noanc', 's2 30ep best(ep23)', 'joint_pretrain/pilotc_v1bA30noanc_l01_s2', 23, 'jointcv1bA30noancl01s2_best_spat', 'jointcv1bA30noancl01s2_best_spec_probe', None, 48000, 'paired v2', {}),
	('V1bA-noanc', 's2 30ep', 'joint_pretrain/pilotc_v1bA30noanc_l01_s2', 30, 'jointcv1bA30noancl01s2_spat', 'jointcv1bA30noancl01s2_spec_probe', None, 48000, 'paired v2', {'ER': 53.8}),
	# spectral HuBERT-it1 CE family (C2 / C4 / C4p share the CE term; 1x labels). 2x arms: own k-means labels -> CE not comparable,
	# listed in §1 only (excluded from §3).
	('spec-CE', 'C2 s1 10ep', 'joint_pretrain/specobj_c2', 10, 'specobjc2_spec_on_spatial', 'specobjc2_spec_probe', None, 50000, '1x', {}),
	('spec-CE', 'C2 s2 10ep', 'joint_pretrain/specobj_c2_s2', 10, 'specobjc2_s2_spec_on_spatial', 'specobjc2_s2_spec_probe', None, 50000, '1x', {}),
	('spec-CE', 'C4 s1 10ep', 'joint_pretrain/specobj_c4', 10, 'specobjc4_spec_on_spatial', 'specobjc4_spec_probe', None, 50000, '1x', {}),
	('spec-CE', 'C4 s2 10ep', 'joint_pretrain/specobj_c4_s2', 10, 'specobjc4_s2_spec_on_spatial', 'specobjc4_s2_spec_probe', None, 50000, '1x', {}),
	('spec-CE', 'C4p s1 10ep', 'joint_pretrain/specobj_c4p', 10, 'specobjc4p_spec_on_spatial', 'specobjc4p_spec_probe', None, 50000, '1x', {}),
	('spec-CE', 'C4p s2 10ep', 'joint_pretrain/specobj_c4p_s2', 10, 'specobjc4p_s2_spec_on_spatial', 'specobjc4p_s2_spec_probe', None, 50000, '1x', {}),
	('spec-2x', 'C2_2x 5ep', 'joint_pretrain/specobj_c2_2x', 5, 'specobjc2_2x_spec_on_spatial', 'specobjc2_2x_spec_probe', None, 100000, '2x', {}),
	('spec-2x', 'C4_2x 5ep', 'joint_pretrain/specobj_c4_2x', 5, 'specobjc4_2x_spec_on_spatial', 'specobjc4_2x_spec_probe', None, 100000, '2x', {}),
]
# for joint runs the spatial label is the SPATIAL encoder (own task) and the probe is the SPECTRAL encoder (own task);
# for spectral runs the spatial label is leakage (not an own task): excluded from §3 spatial correlations.
OWN_SPATIAL = {'ipd16', 'ipd3', 'C', 'V1bA-noanc'}
OWN_SPEECH = {'C', 'V1bA-noanc', 'spec-CE', 'spec-2x'}


def val_at(run_dir, epoch):
	va = {}
	for line in open(os.path.join(EXP, run_dir, 'log.jsonl')):
		try:
			r = json.loads(line)
		except json.JSONDecodeError:
			continue
		if 'val' in r:
			va[round(r['epoch'], 3)] = (r['step'], r['val'])
	k = min(va, key=lambda e: abs(e - epoch))
	step, v = va[k]
	args = json.load(open(os.path.join(EXP, run_dir, 'args.json')))
	lam = args.get('sac_lambda') or 0.0
	recon = v['loss'] - lam * v.get('sac', 0.0) if 'mpg' in v else None  # ipd16 / ipd3: reconstruction part only
	return step, v, recon, args


def spatial(label):
	out = {}
	for t in SPAT:
		best = None
		for d in glob.glob(f'{R}/{t}/{label}__*'):
			try:
				s = json.load(open(f'{d}/summary.json'))
				m = s['metrics']['lineareval']['mean']
			except Exception:
				continue
			if best is None or s.get('date', '') > best[0]:
				best = (s.get('date', ''), m)
		if best:
			out[t] = best[1]
	return out


def speech(fname, model_sub):
	if not fname:
		return {}
	for base in PROBES:
		f = f'{base}/{fname}.jsonl'
		if not os.path.exists(f):
			continue
		rows = [json.loads(l) for l in open(f) if l.strip()]
		rows = [r for r in rows if 'random' not in str(r.get('model', ''))]
		if model_sub:
			rows = [r for r in rows if model_sub in str(r.get('model', ''))] or rows
		if not rows:
			continue
		r = rows[-1]
		out = {}
		for k, kk in (('SC2', 'sc2/linear_acc'), ('SID', 'sid/linear_acc'), ('ER', 'emo/linear_ua')):
			if kk in r:
				out[k] = 100 * r[kk]
		if out:
			return out
	return {}


def main():
	rows = []
	for fam, name, rd, ep, sl, pf, ms, clips, tag, reg in P:
		print("point", fam, name, flush=True)
		step, v, recon, args = val_at(rd, ep)
		bs = args.get('bs', 128)
		m = {**reg, **spatial(sl), **speech(pf, ms)}
		vl = recon if recon is not None else (v.get('ce') if fam.startswith('spec') else v['loss'])
		rows.append({'family': fam, 'point': name, 'run': rd.split('/')[-1], 'epoch': ep, 'steps': step, 'bs': bs,
					 'clips': clips, 'data': tag, 'samples_seen': step * bs, 'audio_h_seen': step * bs * CLIP_S / 3600,
					 'unique_clip_h': clips * CLIP_S / 3600, 'val': vl, 'val_kind': 'recon (10 MPG + MPC)' if recon is not None else ('CE' if fam.startswith('spec') else 'total'),
					 **{k: m.get(k) for k in SPAT + SPEECH}})
	json.dump(rows, open(f'{OUT}/inventory.json', 'w'), indent=1)

	def f(x, nd):
		return '' if x is None else f'{x:.{nd}f}'
	L = ['| family | point | ep | steps | bs | clips (data) | samples seen | audio-h seen | val loss (kind) | TDOA | T60 | DRR | C50 | ABS | SC2 | SID | ER |',
		 '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
	for r in rows:
		L.append(f"| {r['family']} | {r['point']} | {r['epoch']} | {r['steps']:,} | {r['bs']} | {r['clips']:,} ({r['data']}) | {r['samples_seen'] / 1e6:.2f} M | {r['audio_h_seen']:,.0f} | "
				 f"{f(r['val'], 3)} ({r['val_kind']}) | {f(r['TDOA'], 2)} | {f(r['T60'], 3)} | {f(r['DRR'], 2)} | {f(r['C50'], 3)} | {f(r['ABS'], 3)} | "
				 f"{f(r['SC2'], 1)} | {f(r['SID'], 1)} | {f(r['ER'], 1)} |")
	inv = '\n'.join(L)

	# §3: Spearman(val loss, metric) within family. Lower loss "should" mean better: lower MAE (rho > 0) / higher acc (rho < 0).
	S = ['| family | metric | n | Spearman ρ(val, metric) | expected sign if loss tracks quality | agrees? |', '|---|---|---|---|---|---|']
	fams = sorted({r['family'] for r in rows if r['family'] != 'spec-2x'})
	link = {}
	for fam in fams:
		pts = [r for r in rows if r['family'] == fam and r['val'] is not None]
		mets = (SPAT if fam in OWN_SPATIAL else []) + (SPEECH if fam in OWN_SPEECH or fam in ('ipd16', 'ipd3') else [])
		for met in mets:
			xs = [(r['val'], r[met]) for r in pts if r[met] is not None]
			if len(xs) < 4:
				S.append(f'| {fam} | {met} | {len(xs)} | n < 4: not computed | | |')
				continue
			rho, p = spearmanr(*zip(*xs))
			exp = '+' if met in SPAT else ('−' if fam in OWN_SPEECH else '(leakage: none)')
			agree = '' if exp.startswith('(') else ('yes' if (rho > 0) == (exp == '+') else 'no')
			link[f'{fam}/{met}'] = {'n': len(xs), 'rho': float(rho), 'p': float(p)}
			S.append(f'| {fam} | {met} | {len(xs)} | {rho:+.2f} (p {p:.2f}) | {exp} | {agree} |')
	json.dump(link, open(f'{OUT}/probe_link.json', 'w'), indent=1)

	fig, axes = plt.subplots(2, 4, figsize=(18, 8))
	for ax, met in zip(axes.ravel(), SPAT + SPEECH):
		for fam, c in zip(fams, plt.cm.tab10.colors):
			pts = [r for r in rows if r['family'] == fam and r['val'] is not None and r[met] is not None]
			if fam not in OWN_SPATIAL and met in SPAT:
				continue
			if not pts:
				continue
			x = np.array([r['val'] for r in pts]); x = (x - x.min()) / (np.ptp(x) or 1)  # per-family rank-ish scale
			ax.scatter(x, [r[met] for r in pts], color=c, label=fam, s=25)
			for xi, r in zip(x, pts):
				ax.annotate(r['point'], (xi, r[met]), fontsize=5)
		ax.set_title(met); ax.set_xlabel('val loss (min-max scaled within family)')
	axes.ravel()[0].legend(fontsize=7); axes.ravel()[-1].axis('off')
	fig.tight_layout(); fig.savefig(f'{OUT}/fig_loss_vs_probe.png', dpi=110)

	# metric vs steps per family
	fig, axes = plt.subplots(2, 4, figsize=(18, 8))
	for ax, met in zip(axes.ravel(), SPAT + SPEECH):
		for fam, c in zip(sorted({r['family'] for r in rows}), plt.cm.tab10.colors):
			if met in SPAT and fam not in OWN_SPATIAL:
				continue
			pts = sorted([r for r in rows if r['family'] == fam and r[met] is not None], key=lambda r: r['steps'])
			if pts:
				ax.plot([r['steps'] for r in pts], [r[met] for r in pts], 'o', color=c, label=fam)
				for r in pts:
					ax.annotate(r['point'], (r['steps'], r[met]), fontsize=5)
		ax.set_title(met); ax.set_xlabel('optimiser steps')
	axes.ravel()[0].legend(fontsize=7); axes.ravel()[-1].axis('off')
	fig.tight_layout(); fig.savefig(f'{OUT}/fig_metric_vs_steps.png', dpi=110)
	open(f'{OUT}/inventory.md', 'w').write(inv + '\n\n' + '\n'.join(S) + '\n')
	print(inv); print(); print('\n'.join(S))


if __name__ == '__main__':
	main()
