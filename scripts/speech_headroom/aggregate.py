""" Speech headroom (Yotam 2026-12-07 09:35): collect exp/speech_headroom/<base>_<task>_<variant>.json into tables + verdicts.
	Rule (per base, per task; Δ from the full-dimensional base = primary, PCA-256 = check):
	HEADROOM = some block adds >= 3.0 points; NO HEADROOM = every block adds < 1.5; else SMALL.
	Out: exp/speech_headroom/summary.json, summary.md """
import json, os
OUT = '/scratch200/yotams2/SAC-SAR-SSL/exp/speech_headroom'
BLOCKS = ['speaker-paralinguistic', 'content-ish', 'room', 'level-noise', 'spatial-interaural', 'eGeMAPS-88', 'eGeMAPS-18', 'ALL-226']
TASKS = [('sc2', 'SC2'), ('sid', 'SID'), ('iemocap', 'ER')]
BASES = [('c2', 'C2 (specobj_c2 s1)'), ('gramt', 'GRAM-T binaural-frame')]
REG = {'c2': {'SC2': 28.4, 'SID': 38.6, 'ER': 53.1}, 'gramt': {'SC2': 71.2, 'SID': 62.4, 'ER': 62.9}}  # probe rows (C2: 2-seed mean)
J = lambda b, t, v: json.load(open(f'{OUT}/{b}_{t}_{v}.json'))


def verdict(ds):
	m = max(ds.values())
	return 'HEADROOM' if m >= 3.0 else ('NO HEADROOM' if m < 1.5 else 'SMALL'), m


S, md = {}, []
for b, bl in BASES:
	md += [f'### {bl}', '']
	S[b] = {}
	for t, L in TASKS:
		fu, pc, al = J(b, t, 'full'), J(b, t, 'pca'), J('c2', t, 'alone')
		d_full = {B: fu['blocks'][B]['dacc'] for B in BLOCKS}; d_pca = {B: pc['blocks'][B]['dacc'] for B in BLOCKS}
		v, m = verdict(d_full); vp, mp = verdict(d_pca)
		best = max(BLOCKS, key=lambda B: d_full[B])
		S[b][L] = {'verdict': v, 'max_dacc': m, 'best_block': best, 'verdict_pca': vp, 'max_dacc_pca': mp,
				   'best_block_pca': max(BLOCKS, key=lambda B: d_pca[B]), 'agree': v == vp,
				   'acc_base': fu['acc_base'], 'acc_base_pca': pc['acc_base'], 'readout': fu['readout'], 'dim': fu['dim'],
				   'pca_var': pc['pca_var'], 'registry_probe': REG[b][L], 'd_full': d_full, 'd_pca': d_pca,
				   'top_best': fu['blocks'][best]['top'][:10], 'n_classes': fu['n_classes'], 'n_ref': fu['n_ref'], 'n_query': fu['n_query']}
		md += [f'**{L}** ({fu["n_classes"]} classes, ref {fu["n_ref"]} / query {fu["n_query"]}; base readout {fu["readout"]}, {fu["dim"]}-d). '
			   f'Base alone: {fu["acc_base"]:.1f} (PCA-256: {pc["acc_base"]:.1f}, {100 * pc["pca_var"]:.0f} % var; probe registry {REG[b][L]:.1f}).', '',
			   '| block | n feat | block alone | base ⊕ block | **Δacc** | Δ bal. acc | PCA-256 ⊕ block | Δacc (PCA-256) |',
			   '|---|---|---|---|---|---|---|---|']
		for B in BLOCKS:
			f, p = fu['blocks'][B], pc['blocks'][B]
			md.append(f'| {B} | {fu["block_sizes"][B]} | {al["blocks"][B]["acc"]:.1f} | {f["acc"]:.1f} | **{f["dacc"]:+.1f}** | {f["dbacc"]:+.1f} | {p["acc"]:.1f} | {p["dacc"]:+.1f} |')
		md += ['', f'→ **{v}** (max Δ {m:+.1f}, {best}); PCA-256 check: {vp} (max Δ {mp:+.1f}, {S[b][L]["best_block_pca"]}) → '
			   + ('agree.' if v == vp else '**disagree**.'), '']
md += ['### Verdicts', '', '| base | SC2 | SID | ER |', '|---|---|---|---|']
for b, bl in BASES:
	md.append(f'| {bl} | ' + ' | '.join(f'**{S[b][L]["verdict"]}** ({S[b][L]["max_dacc"]:+.1f}, {S[b][L]["best_block"]}); PCA {S[b][L]["verdict_pca"]} ({S[b][L]["max_dacc_pca"]:+.1f})' for _, L in TASKS) + ' |')
md += ['', '### Top-10 features of the best block (standardised coefficient L2 norm over classes, base ⊕ block fit, full base)', '']
for b, bl in BASES:
	for _, L in TASKS:
		s = S[b][L]
		md.append(f'- **{bl}, {L}, {s["best_block"]} (Δ {s["max_dacc"]:+.1f}):** ' + ', '.join(f'{n} ({v:.2f})' for n, v in s['top_best']))
inc = json.load(open('/scratch200/yotams2/SAC-SAR-SSL/exp/cue_atlas/incremental.json'))['speech']
r = {L: inc[L]['primary'] for L in ('SC2', 'SID', 'ER')}
S['repro_1203'] = {L: {'1203': {'acc_base': r[L]['acc_base'], 'dacc': r[L]['dacc']},
					   'now': {'acc_base': S['c2'][L]['acc_base'], 'dacc': S['c2'][L]['d_full']['eGeMAPS-18']}} for L in r}
md += ['', '### 12-03 reproduction (C2 ⊕ eGeMAPS-18, primary readout)', '', '| task | 12-03 base | 12-03 Δ | now base | now Δ |', '|---|---|---|---|---|']
for L, v in S['repro_1203'].items():
	md.append(f"| {L} | {v['1203']['acc_base']:.1f} | {v['1203']['dacc']:+.1f} | {v['now']['acc_base']:.1f} | {v['now']['dacc']:+.1f} |")
json.dump(S, open(f'{OUT}/summary.json', 'w'), indent=1)
open(f'{OUT}/summary.md', 'w').write('\n'.join(md))
print('\n'.join(md))

# ---- missingness follow-up (Yotam 12-07 10:05; best block per base x task, full-dim base)
md2 = ['', '### Missingness follow-up (best block ⊕ binary NaN indicators for block features > 10 % NaN on ref)', '',
	   '| base | task | best block | n indicators | Δ block | Δ block ⊕ indicators | change | indicators alone | top indicators |',
	   '|---|---|---|---|---|---|---|---|---|']
S['missing'] = {}
for b, bl in BASES:
	for t, L in TASKS:
		fn = f'{OUT}/{b}_{t}_missing.json'
		if not os.path.exists(fn):
			md2.append(f'| {bl} | {L} | (missing file) | | | | | | |'); continue
		m = json.load(open(fn)); S['missing'][f'{b}_{L}'] = m
		if m['n_indicators'] == 0:
			md2.append(f"| {bl} | {L} | {m['best_block']} | 0 | {m['dacc_block']:+.1f} | = | 0 (no feature > 10 % NaN) | – | – |")
		else:
			md2.append(f"| {bl} | {L} | {m['best_block']} | {m['n_indicators']} | {m['dacc_block']:+.1f} | {m['dacc_block_ind']:+.1f} | "
					   f"**{m['change']:+.1f}** | {m['acc_indicators_alone']:.1f} | " + ', '.join(n for n, _ in m['top_indicators'][:3]) + ' |')
for t, L in TASKS:
	m = S['missing'].get(f'c2_{L}') or S['missing'].get(f'gramt_{L}')
	if m:
		md2.append(f"\n{L}: features > 10 % NaN on ref ({len(m['all_features_over_thr'])}): " +
				   ', '.join(f'{n} [{f}, {100 * x:.0f} %]' for n, f, x in sorted(m['all_features_over_thr'], key=lambda r: -r[2])))
json.dump(S, open(f'{OUT}/summary.json', 'w'), indent=1)
open(f'{OUT}/summary.md', 'a').write('\n'.join(md2))
print('\n'.join(md2))
