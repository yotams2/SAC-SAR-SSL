""" Cue atlas §4 (rules: Yotam 2026-12-02 23:20, 23:45; 2026-12-03 00:11). Reads rel_{spatial,speech,mono}.json and
	label_free.json; writes exp/cue_atlas/verdict.json and sec34.md (the README's §2-subset / §3 / §4 tables).
	PRIMARY test, over ALL features, per task family:
	  spatial: label relevance = max over TDOA / T60 / DRR / C50 / ABS of the grouped-by-room CV R^2 (gcvR2_*);
	           label-free score = combined_spatial
	  speech:  label relevance = max over SC2 / SID / ER of the query eta^2 (binaural); label-free = combined_speech
	  pass = Spearman rho >= 0.5 AND >= 3 of the label-based top-5 in the label-free top-5.
	  WORKS = both pass, PARTIAL = one, FAILS = none. Per-feature-family grid = context only. """
import json, os
import numpy as np
from scipy.stats import spearmanr
D = '/scratch200/yotams2/SAC-SAR-SSL/exp/cue_atlas'
SPAT = ['TDOA', 'T60', 'DRR', 'C50', 'ABS']
SPEECH = {'sc2': 'SC2', 'sid': 'SID', 'iemocap': 'ER'}
FAMS = ['spatial-interaural', 'room', 'speaker-paralinguistic', 'content-ish', 'level-noise']
FS = {'spatial-interaural': 'interaural', 'room': 'room', 'speaker-paralinguistic': 'paraling.', 'content-ish': 'content', 'level-noise': 'level'}
J = lambda n: json.load(open(f'{D}/{n}'))
rs, rp, rm, lf = J('rel_spatial.json'), J('rel_speech.json'), J('rel_mono.json'), J('label_free.json')['features']


def task_rel():
	""" {task: {feature: relevance}} and task family of each task """
	T = {L: {k: v[f'gcvR2_{L}'] for k, v in rs['features'].items()} for L in SPAT}
	for t, L in SPEECH.items():
		T[L] = {k: v['eta2_query'] for k, v in rp[t]['features'].items() if v['eta2_query'] == v['eta2_query']}
	return T


TR = task_rel()
TF = {L: 'spatial' for L in SPAT}; TF.update({L: 'speech' for L in SPEECH.values()})


def family_rel(tf):
	tasks = [L for L in TR if TF[L] == tf]
	common = set.intersection(*[set(TR[L]) for L in tasks]) & set(lf)
	return {k: max(TR[L][k] for L in tasks) for k in common}


def ranks(score):
	""" feature -> 1-based rank, descending """
	return {k: i + 1 for i, k in enumerate(sorted(score, key=lambda q: -score[q]))}


def test(rel, lfs, feats):
	feats = sorted(feats)
	if len(feats) < 3:
		return None
	a, b = [rel[k] for k in feats], [lfs[k] for k in feats]
	rho = float(spearmanr(a, b).correlation)
	t5r = sorted(feats, key=lambda k: -rel[k])[:5]; t5l = sorted(feats, key=lambda k: -lfs[k])[:5]
	ov = len(set(t5r) & set(t5l))
	return {'n': len(feats), 'rho': rho, 'top5_overlap': ov, 'pass': bool(rho >= 0.5 and ov >= 3), 'top5_label': t5r, 'top5_labelfree': t5l}


res = {'primary': {}, 'grid': {}}
for tf in ('spatial', 'speech'):
	rel = family_rel(tf); lfs = {k: lf[k][f'combined_{tf}'] for k in rel}
	res['primary'][tf] = test(rel, lfs, rel.keys())
	res['grid'][tf] = {F: test(rel, lfs, [k for k in rel if lf[k]['family'] == F]) for F in FAMS}
npass = sum(res['primary'][tf]['pass'] for tf in ('spatial', 'speech'))
res['verdict'] = {2: 'WORKS', 1: 'PARTIAL', 0: 'FAILS'}[npass]
json.dump(res, open(f'{D}/verdict.json', 'w'), indent=1)

f2 = lambda x: f'{x:.2f}'
f3 = lambda x: f'{x:.3f}'
md = []
W = md.append
# ---------------------------------------------------------------- subsets (§2 additions)
W('### Training-code cues and the two eGeMAPS sets as probes (§2 addition, 12-03)\n')
W('SAC-5 = the 5 SAC cues exactly as ipd16_sac computes them (normalised, clamped); eGeMAPS-18 = the mono eg18 / C4 cues '
  '(sac-ssamba extract_acoustic_features, eg18_stats normalisation); eGeMAPS-88 = opensmile eGeMAPSv02 functionals. '
  'Spatial: ridge R² on grouped-by-room CV / 20-room test. Speech: logistic-regression accuracy (%) on the query set; '
  'binaural = reverberant mid of the binaural probe clips, clean = the same draw as clean mono.\n')
W('| subset | n | ' + ' | '.join(f'{L} gcv / test' for L in SPAT) + ' |')
W('|---|---|' + '---|' * len(SPAT))
for F in ('SUB:SAC-5', 'SUB:eGeMAPS-18', 'SUB:eGeMAPS-88'):
	d = rs['families'].get(F)
	if d:
		W(f"| {F[4:]} | {d['n_features']} | " + ' | '.join(f"{f2(d[L]['gcvR2'])} / {f2(d[L]['R2'])}" for L in SPAT) + ' |')
W('')
W('| subset | ' + ' | '.join(f'{L} binaural / clean' for L in SPEECH.values()) + ' |')
W('|---|' + '---|' * len(SPEECH))
for F in ('SUB:SAC-5', 'SUB:eGeMAPS-18', 'SUB:eGeMAPS-88'):
	cells = []
	for t in SPEECH:
		b = rp[t]['families'].get(F); c = rm.get(t, {}).get('families', {}).get(F)
		cells.append(f"{b['acc'] * 100:.1f} / " + (f"{c['acc'] * 100:.1f}" if c else '–') if b else '–')
	W(f'| {F[4:]} | ' + ' | '.join(cells) + ' |')
W('\nChance / majority: ' + ', '.join(f"{L} {rp[t]['chance'] * 100:.1f} / {rp[t]['majority'] * 100:.1f} %" for t, L in SPEECH.items()) + '.\n')
# ---------------------------------------------------------------- §3
W('## Label-free criteria (§3)\n')
W('4,000 clips of the 1× pretraining set (no downstream label read). ICC(1) from the two ~2-s halves; novelty = 1 − 5-fold '
  'held-out ridge R² from the pooled embedding of the matching reconstruction-only encoder (interaural / room → ipd16_nosac; '
  'paralinguistic / content → C2 = specobj_c2; level → ipd16_nosac for the spatial tasks, C2 for the speech tasks; Yotam 12-03 00:11); '
  'redundancy = max |r| with any other feature; **combined = max(ICC, 0) × novelty**.\n')
W('| family | n | median ICC | median novelty (spatial base / speech base) | median redundancy |')
W('|---|---|---|---|---|')
for F in FAMS:
	v = [x for x in lf.values() if x['family'] == F]
	if v:
		W(f"| {F} | {len(v)} | {f2(np.median([x['icc'] for x in v]))} | {f2(np.median([x['novelty_spatial'] for x in v]))} / {f2(np.median([x['novelty_speech'] for x in v]))} | {f2(np.median([x['redundancy'] for x in v]))} |")
W('')
for tf in ('spatial', 'speech'):
	rel = family_rel(tf); lfs = {k: lf[k][f'combined_{tf}'] for k in rel}
	W(f'Label-free top-15 ({tf} base encoders; {len(rel)} features):\n')
	W('| # | feature | family | ICC | novelty | redundancy (with) | combined |')
	W('|---|---|---|---|---|---|---|')
	for i, k in enumerate(sorted(lfs, key=lambda q: -lfs[q])[:15]):
		x = lf[k]
		W(f"| {i + 1} | {k} | {FS[x['family']]} | {f2(x['icc'])} | {f2(x['novelty_' + tf])} | {f2(x['redundancy'])} ({x['redundant_with']}) | {f3(lfs[k])} |")
	W('')
sp = sorted(((k, v['eta2_speaker']) for k, v in lf.items() if v['family'] == 'speaker-paralinguistic' and v['eta2_speaker'] == v['eta2_speaker']), key=lambda kv: -kv[1])
W('Extra (diagnostic): WSJ0-speaker η² on the pretraining clips, top paralinguistic features: ' + ', '.join(f'{k} {f2(e)}' for k, e in sp[:8]) + '.\n')
# ---------------------------------------------------------------- §4
W('## §4 verdict (rules pre-registered 12-02 23:20; primary test fixed 12-03 00:11)\n')
for tf in ('spatial', 'speech'):
	p = res['primary'][tf]
	W(f"- **{tf}** (all {p['n']} features; relevance = max over {'TDOA/T60/DRR/C50/ABS grouped-CV R²' if tf == 'spatial' else 'SC2/SID/ER query η²'}): "
	  f"Spearman ρ = {f2(p['rho'])}, top-5 overlap {p['top5_overlap']} / 5 → **{'PASS' if p['pass'] else 'FAIL'}**. "
	  f"Label top-5: {', '.join(p['top5_label'])}; label-free top-5: {', '.join(p['top5_labelfree'])}.")
W(f"\n**Verdict: {res['verdict']}** (WORKS = both task families pass, PARTIAL = one, FAILS = none).\n")
W('Per-feature-family grid (context only): ρ / top-5 overlap (n).\n')
W('| task family | ' + ' | '.join(FS[F] for F in FAMS) + ' |')
W('|---|' + '---|' * len(FAMS))
for tf in ('spatial', 'speech'):
	W(f'| {tf} | ' + ' | '.join((f"{f2(g['rho'])} / {g['top5_overlap']} ({g['n']})" if g else '–') for g in (res['grid'][tf][F] for F in FAMS)) + ' |')
W('')
# ---------------------------------------------------------------- per-task oracle vs label-free
W('### Per task: oracle top-10 (label relevance) vs label-free top-10\n')
W('Oracle = ranking by this task\'s label relevance (spatial: grouped-by-room CV R² of a 1-D fit; speech: query η²). '
  'Label-free = combined score of the task\'s family (same list for all tasks of a family). "LF rank" = label-free rank of the oracle feature; '
  '"oracle rank" = this task\'s rank of the label-free feature. Ranks are out of the features scored for both.\n')
POS = {}
for L in TR:
	tf = TF[L]; feats = set(TR[L]) & set(lf)
	rel = {k: TR[L][k] for k in feats}; lfs = {k: lf[k][f'combined_{tf}'] for k in feats}
	ro, rl = ranks(rel), ranks(lfs)
	POS[L] = (ro, rl, len(feats))
	o10 = sorted(rel, key=lambda q: -rel[q])[:10]; l10 = sorted(lfs, key=lambda q: -lfs[q])[:10]
	unit = 'gcv R²' if tf == 'spatial' else 'η²'
	W(f'**{L}** ({len(feats)} features)\n')
	W(f'| # | oracle feature | family | {unit} | LF rank | label-free feature | family | score | oracle rank |')
	W('|---|---|---|---|---|---|---|---|---|')
	for i in range(10):
		a, b = o10[i], l10[i]
		W(f"| {i + 1} | {a} | {FS[lf[a]['family']]} | {f3(rel[a])} | {rl[a]} | {b} | {FS[lf[b]['family']]} | {f3(lfs[b])} | {ro[b]} |")
	W('')
W('### Where SAC-5 and eGeMAPS-18 land\n')
for tf in ('spatial', 'speech'):
	tasks = [L for L in TR if TF[L] == tf]
	cues = sorted(k for k in lf if k.startswith('sac5_')) + sorted((k for k in lf if k.startswith('eg18_')), key=lambda q: (q.split('_')[1], q))
	n = POS[tasks[0]][2]
	W(f'{tf.capitalize()} tasks (rank out of ~{n}; LF = label-free rank under the {tf} base encoders):\n')
	W('| cue | LF rank | ' + ' | '.join(f'{L} rank' for L in tasks) + ' |')
	W('|---|---|' + '---|' * len(tasks))
	for k in cues:
		if k in POS[tasks[0]][1]:
			W(f'| {k} | {POS[tasks[0]][1][k]} | ' + ' | '.join(str(POS[L][0].get(k, '–')) for L in tasks) + ' |')
	W('')
open(f'{D}/sec34.md', 'w').write('\n'.join(md))
print('\n'.join(md))
print(f"[verdict] {res['verdict']}: " + '; '.join(f"{tf} rho {res['primary'][tf]['rho']:.2f} overlap {res['primary'][tf]['top5_overlap']}" for tf in ('spatial', 'speech')))
