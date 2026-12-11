"""RealMAN DRR (report-only; Yotam 12-11 spec / 12-12 go): aggregate stage_drr.py outputs -> drr_labels.json (stem -> whole-utterance DRR, dB)
+ checks: coverage of the probe clips, dp/ch0 alignment (best lag, zero-lag / peak correlation, DRR at the best lag), gain, noise floor share
of E_res and the DRR bias it implies, crop vs whole DRR, and the per-scene mean DRR vs metadata T60 (Pearson + Spearman; scenes with T60).
usage: python drr_aggregate.py DRR_DIR PROBE_META SCENE_INFO OUT_JSON"""
import glob, json, os, sys
import numpy as np
D, PM, SI, OUT = sys.argv[1:5]
tasks = [l.split() for l in open('/scratch200/yotams2/realman/lists/drr.tsv') if l.strip()]
done = {os.path.basename(p)[:-5] for p in glob.glob(f'{D}/*.done')}
missing = [f'{a}_{b}' for a, b in tasks if f'{a}_{b}' not in done]
rows = {}
for p in glob.glob(f'{D}/*.jsonl'):
	sp, sc = os.path.basename(p)[:-6].split('_', 1)
	for l in open(p):
		r = json.loads(l); r['scene'], r['split'] = sc, sp; rows[r['stem']] = r
probe = [json.loads(l) for l in open(PM)]
cov = {}
for m in probe:
	if m['split'] == 'test_ctx': continue
	c = cov.setdefault(m['split'], [0, 0]); c[1] += 1; c[0] += m['stem'] in rows
json.dump({s: r['drr'] for s, r in rows.items() if np.isfinite(r['drr'])}, open(f'{D}/drr_labels.json', 'w'))
A = lambda k, rr=None: np.array([r[k] for r in (rr or rows.values()) if r.get(k) is not None], dtype=float)
nz = [r for r in rows.values() if r['lag'] != 0]
T60 = {k: float(v['T60']) for k, v in json.load(open(SI)).items() if isinstance(v, dict) and v.get('T60') not in (None, 'None', '')}
by = {}
for r in rows.values(): by.setdefault(r['scene'], []).append(r['drr'])
sm = {c: float(np.mean(v)) for c, v in by.items()}
cs = sorted(c for c in sm if c in T60)
x, y = np.array([T60[c] for c in cs]), np.array([sm[c] for c in cs])
rank = lambda v: np.argsort(np.argsort(v)).astype(float)
lx, = np.log(x),
res = dict(missing_tasks=missing, n_rows=len(rows), probe_coverage=cov,
	drr=dict(median=float(np.median(A('drr'))), p5_p95=np.percentile(A('drr'), [5, 95]).tolist()),
	lag=dict(n_nonzero=len(nz), share_nonzero=len(nz) / len(rows), abs_lag_ms_p50_p95_nonzero=(np.percentile(np.abs(A('lag', nz)), [50, 95]) / 48).tolist() if nz else None,
		cc0_over_peak_p5_p50_nonzero=np.percentile(A('cc0_over_peak', nz), [5, 50]).tolist() if nz else None,
		drr_change_if_shifted_p50_p95=np.percentile(np.abs(A('drr_at_lag', nz) - A('drr', nz)), [50, 95]).tolist() if nz else None),
	gain=dict(p5_p50_p95=np.percentile(A('gain'), [5, 50, 95]).tolist()),
	corr0=dict(p5_p50_p95=np.percentile(A('corr0'), [5, 50, 95]).tolist()),
	noise=dict(share_of_Eres_p50_p95_max=np.percentile(A('noise_share'), [50, 95, 100]).tolist(),
		drr_bias_db_p50_p95=np.percentile(A('drr_nc') - A('drr', [r for r in rows.values() if r.get('drr_nc') is not None]), [50, 95]).tolist(),
		n_noise_above_Eres=int(sum(r.get('drr_nc') is None for r in rows.values()))),
	crop_vs_whole=dict(n=int(len(A('drr_crop'))), median_abs_diff=float(np.median(np.abs(A('drr_crop') - A('drr', [r for r in rows.values() if r.get('drr_crop') is not None])))),
		r=float(np.corrcoef(A('drr_crop'), A('drr', [r for r in rows.values() if r.get('drr_crop') is not None]))[0, 1])),
	t60=dict(n_scenes=len(cs), pearson=float(np.corrcoef(x, y)[0, 1]), pearson_logT60=float(np.corrcoef(np.log(x), y)[0, 1]), spearman=float(np.corrcoef(rank(x), rank(y))[0, 1]),
		scenes_without_t60=sorted(set(sm) - set(cs))),
	per_scene={c: dict(n=len(by[c]), mean=sm[c], std=float(np.std(by[c])), t60=T60.get(c), split=sorted({r['split'] for r in rows.values() if r['scene'] == c})) for c in sorted(sm)})
json.dump(res, open(OUT, 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != 'per_scene'}, indent=1))
for c, v in sorted(res['per_scene'].items(), key=lambda z: z[1]['mean']): print(f"{c:20s} {'/'.join(v['split']):15s} n {v['n']:5d} DRR {v['mean']:6.2f} ± {v['std']:5.2f} dB  T60 {v['t60']}")
