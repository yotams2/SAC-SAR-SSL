""" Spectral 2x prep report (Yotam 2026-12-03 12:45): 1x -> 2x shifts of the recomputed targets and statistics.
	k-means (exp/hubert_labels vs hubert_labels_2x): cluster-usage entropy (nats; = ln perplexity) / used clusters / max share,
	  on pretrain and preval, and for the 2x labels separately on the 1x part (rows < 50,000) and the LibriSpeech half.
	eGeMAPS-18 (exp/eg18_cues vs eg18_cues_2x): per-dim mean shift (1x std units), std change (fraction of 1x std),
	  group medians, clamp fractions; and a reproduction check: the 2x run's raw cues on the 1x clips vs the 1x raw cues
	  (same code, same clips): PASS = the 1x mean / std recomputed from the 2x run's 1x rows match eg18_stats.json within
	  1e-3 of the 1x std on every dim (per-entry differences reported as info). Exit 1 if that check fails. """
import json, sys
import numpy as np
X = '/scratch200/yotams2/SAC-SAR-SSL/exp'
ok = True


def usage(lab):
	v = lab[lab >= 0].astype(np.int64); c = np.bincount(v, minlength=100); p = c / c.sum(); q = p[p > 0]
	return {'entropy_nats': float(-(q * np.log(q)).sum()), 'max_entropy': float(np.log(100)), 'used': int((c > 0).sum()), 'max_share': float(p.max())}


if 'kmeans' in sys.argv[1:]:
	a, b = json.load(open(f'{X}/hubert_labels/info.json')), json.load(open(f'{X}/hubert_labels_2x/info.json'))
	print(f"[kmeans] fit clips 1x {a['fit_clips']} / 2x {b['fit_clips']}; inertia per frame 1x {a['inertia_per_frame']:.1f} / 2x {b['inertia_per_frame']:.1f}")
	for sp in ('pretrain', 'preval'):
		print(f"[kmeans] {sp}: usage entropy 1x {np.log(a[sp]['usage_perplexity']):.4f} / 2x {np.log(b[sp]['usage_perplexity']):.4f} nats "
			  f"(max {np.log(100):.4f}); used {a[sp]['used_clusters']} / {b[sp]['used_clusters']}; max share {a[sp]['max_share']:.4f} / {b[sp]['max_share']:.4f}")
	L = np.load(f'{X}/hubert_labels_2x/kmeans_labels_pretrain.npy', mmap_mode='r')
	assert L.shape[0] == 100000, L.shape
	for name, part in (('2x labels on the 1x clips', L[:50000]), ('2x labels on the LibriSpeech half', L[50000:])):
		u = usage(np.asarray(part)); print(f"[kmeans] {name}: entropy {u['entropy_nats']:.4f} nats, used {u['used']}, max share {u['max_share']:.4f}")
if 'eg18' in sys.argv[1:]:
	a, b = json.load(open(f'{X}/eg18_cues/eg18_stats.json')), json.load(open(f'{X}/eg18_cues_2x/eg18_stats.json'))
	assert a['groups'] == b['groups'] and a['features'] == b['features']
	ma, sa, mb, sb = map(np.array, (a['mean'], a['std'], b['mean'], b['std']))
	names = [None] * 18
	for g, idx in a['groups'].items():
		for k, i in enumerate(idx):
			names[i] = f'{g}_{k}'
	print('[eg18] per dim: mean shift (1x std) / std change (fraction of 1x std):')
	for i, n in enumerate(names):
		print(f'   {n:16s} {(mb[i] - ma[i]) / sa[i]:+.3f} / {(sb[i] - sa[i]) / sa[i]:+.3f}')
	print(f"[eg18] max |mean shift| {np.abs((mb - ma) / sa).max():.3f} 1x std; group medians 1x {a['group_medians']} / 2x {b['group_medians']}")
	print(f"[eg18] clamp fraction pretrain 1x {a['clip_frac']['pretrain']:.4f} / 2x {b['clip_frac']['pretrain']:.4f}")
	r1 = np.load(f'{X}/eg18_cues/eg18_pretrain_raw.npy').astype(np.float64)
	r2 = np.load(f'{X}/eg18_cues_2x/eg18_pretrain_raw.npy', mmap_mode='r')
	assert r2.shape == (100000, 18), r2.shape
	d = np.abs(np.asarray(r2[:50000], dtype=np.float64) - r1) / (np.abs(r1) + 1e-6 * np.abs(r1).mean(0) + 1e-12)
	mx = float(d.max()); fr = float((d > 1e-3).mean())
	print(f"[eg18] per-entry (2x run's raw cues on the 1x clips vs 1x raw): max rel diff {mx:.2e}, fraction of entries > 1e-3 {fr:.2e} (info)")
	n1 = np.asarray(r2[:50000], dtype=np.float64); m1, s1 = n1.mean(0), n1.std(0, ddof=1)
	dm, ds = np.abs(m1 - ma) / sa, np.abs(s1 - sa) / sa
	good = bool(dm.max() <= 1e-3 and ds.max() <= 1e-3)
	ok &= good
	print(f"[eg18] reproduction of the 1x normalisation stats from the 2x run's 1x rows: max |d mean| {dm.max():.2e}, max |d std| {ds.max():.2e} (1x std units) -> {'PASS' if good else 'FAIL'}")
	p1, p2 = np.load(f'{X}/eg18_cues/eg18_preval_raw.npy'), np.load(f'{X}/eg18_cues_2x/eg18_preval_raw.npy')
	print(f"[eg18] preval raw identical procedure: max abs diff {np.abs(p1.astype(np.float64) - p2).max():.2e}")
sys.exit(0 if ok else 1)
