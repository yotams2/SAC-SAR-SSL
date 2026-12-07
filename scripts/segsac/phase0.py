""" SC2 segment-level SAC, Phase 0 screen (Yotam 2026-12-07 11:15; rules in results/decisions.md, results c248295).
	Is DTW-MFCC similarity a keyword cue beyond C2 / GRAM-T? CPU only (C2 query embeddings: emb_queries.py, GPU, nice 100).
	Leakage rule: refs = SC2 TRAIN (the atlas SC2 probe REF draw, train split, 30 / keyword, seed 0); queries = 2,000 from
	SC2 VALIDATION (preval), stratified, numpy seed 20261207. The probe test / query set is never read.
	modes (argv[1]):
	  dtw  : MFCC + VAD trim of refs / queries, DTW matrices Q x R and R x R, (a) 1-NN / 5-NN accuracy, (b) perplexity-10
	         soft-weight accuracy, class-score vectors for (c) -> exp/segsac/phase0/dtw.npz + dtw.json
	  wsj0 : 1x WSJ0 pretraining clips, 20 batches x 128 clips, 0.64-s windows (4 columns, hop 2), >= 50 % energetic,
	         S = 256 per batch: DTW distance quantiles, eff. neighbours before / after same-clip masking, same-clip mass
	         -> wsj0.json (also times the batched DTW on CPU)
	  lr   : (c) logistic regression base vs base (+) 35-d class scores, C2 and GRAM-T -> lr.json; gate -> gate.json
	env SMOKE=1: tiny sizes. """
import json, os, sys, time, warnings
import numpy as np, torch
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.expanduser('~/SAC-SAR-SSL/code'))
sys.path.insert(0, os.path.expanduser('~/sac-ssamba/src')); sys.path.insert(0, os.path.expanduser('~/sac-ssamba/src/binaural_dual_stream_sac'))
import dtw_mfcc as dm  # noqa: E402

SMOKE = os.environ.get('SMOKE') == '1'
OUT = '/scratch200/yotams2/SAC-SAR-SSL/exp/segsac/phase0' + ('_smoke' if SMOKE else '')
ATLAS = '/scratch200/yotams2/SAC-SAR-SSL/exp/cue_atlas'
DATA = '/scratch200/yotams2/sac-ssamba/data'
TAR = '/scratch200/yotams2/SAC-SAR-SSL/data/MicSig/simu_pretrain.tar'
NQ, QSEED, PERP = 2000, 20261207, 10
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))
t00 = time.time()


def log(*a):
	print(f'[{time.time() - t00:7.0f}s]', *a, flush=True)


def jload(name):
	d = json.load(open(f'{DATA}/speechcommands_spatial_{name}.json'))
	return d['data'] if isinstance(d, dict) else d


def draw():
	""" -> refs (wav ids as in the atlas feats file, keywords), queries (wav ids, keywords). Deterministic. """
	kw_tr = {d['wav']: d['keyword'] for d in jload('pretrain')}
	rid = [str(i) for i in np.load(f'{ATLAS}/feats_speech_sc2_ref.npz', allow_pickle=True)['ids']]
	ry = [kw_tr[i] for i in rid]
	val = jload('preval')
	by = {}
	for d in val:
		by.setdefault(d['keyword'], []).append(d['wav'])
	cls = sorted(by)
	assert len(cls) == 35 and sorted(set(ry)) == cls
	rng = np.random.default_rng(QSEED)
	extra = set(rng.permutation(cls)[:NQ - 35 * (NQ // 35)].tolist())
	qid, qy = [], []
	for c in cls:
		n = NQ // 35 + (c in extra)
		for w in rng.choice(sorted(by[c]), n, replace=False):
			qid.append(str(w)); qy.append(c)
	if SMOKE:
		sel = list(range(0, len(rid), 15)); rid, ry = [rid[i] for i in sel], [ry[i] for i in sel]
		sel = list(range(0, len(qid), 20)); qid, qy = [qid[i] for i in sel], [qy[i] for i in sel]
	return rid, ry, qid, qy


def load_mid(wav):
	import soundfile
	from data_paths import remap_wav_path
	x, sr = soundfile.read(remap_wav_path(wav), dtype='float32'); assert sr == 16000 and x.ndim == 2
	return dm.mid_channel(torch.from_numpy(x))


def seq(wav):
	m = load_mid(wav)
	a, b = dm.vad_trim(m)
	f = dm.mfcc13(m)[a:b]
	return dm.cmvn_unit(f), (a, b, m.shape[0])


def mode_dtw():
	rid, ry, qid, qy = draw()
	json.dump({'refs': list(zip(rid, ry)), 'queries': list(zip(qid, qy))}, open(f'{OUT}/draw.json', 'w'))
	log(f'refs {len(rid)} queries {len(qid)}')
	R = [seq(w) for w in rid]; Q = [seq(w) for w in qid]
	lr_ = np.array([s[0].shape[0] for s in R]); lq = np.array([s[0].shape[0] for s in Q])
	log(f'MFCC done; trimmed frames ref min/med/max {lr_.min()}/{np.median(lr_):.0f}/{lr_.max()}, '
		f'query {lq.min()}/{np.median(lq):.0f}/{lq.max()}')
	Rs, Qs = [s[0] for s in R], [s[0] for s in Q]
	DQR = dm.dtw_matrix(Qs, Rs, chunk=8192).numpy(); log(f'DTW Q x R {DQR.shape} done')
	DRR = dm.dtw_matrix(Rs, Rs, chunk=8192).numpy(); log(f'DTW R x R {DRR.shape} done')
	assert np.isfinite(DQR).all() and np.isfinite(DRR).all()
	asym = float(np.abs(DRR - DRR.T).max()); diag = float(np.abs(np.diag(DRR)).max())
	cls = sorted(set(ry)); ci = {c: k for k, c in enumerate(cls)}
	yr = np.array([ci[c] for c in ry]); yq = np.array([ci[c] for c in qy])
	# (a) kNN
	o = np.argsort(DQR, 1)
	acc1 = float((yr[o[:, 0]] == yq).mean() * 100)
	pred5 = []
	for i in range(len(yq)):
		nb = o[i, :5]; votes = {}
		for j in nb:
			v = votes.setdefault(yr[j], [0, 0.0]); v[0] += 1; v[1] += DQR[i, j]
		pred5.append(min(votes, key=lambda c: (-votes[c][0], votes[c][1])))
	acc5 = float((np.array(pred5) == yq).mean() * 100)
	# (b) perplexity-10 soft weights over refs
	allowQ = torch.ones(DQR.shape, dtype=torch.bool)
	WQ = dm.perplexity_targets_masked(torch.from_numpy(DQR), PERP, allowQ).numpy()
	allowR = ~torch.eye(len(rid), dtype=torch.bool)
	WR = dm.perplexity_targets_masked(torch.from_numpy(DRR), PERP, allowR).numpy()
	onehot = np.eye(len(cls))[yr]
	massQ, massR = WQ @ onehot, WR @ onehot  # refs: leave-one-out (diagonal excluded)
	accb = float((massQ.argmax(1) == yq).mean() * 100)
	effQ = dm.eff_neighbours(torch.from_numpy(WQ)).numpy()
	# (c) class scores: primary = -(per-class 1-NN distance), refs leave-one-out
	DRl = DRR.copy(); np.fill_diagonal(DRl, np.inf)
	nnQ = np.stack([DQR[:, yr == k].min(1) for k in range(len(cls))], 1)
	nnR = np.stack([DRl[:, yr == k].min(1) for k in range(len(cls))], 1)
	np.savez(f'{OUT}/dtw.npz', DQR=DQR, DRR=DRR, yr=yr, yq=yq, classes=np.array(cls), scoreQ=-nnQ, scoreR=-nnR,
			 massQ=massQ, massR=massR, lr=lr_, lq=lq)
	# same-class vs other-class distance (context)
	same = DQR[yq[:, None] == yr[None]]; other = DQR[yq[:, None] != yr[None]]
	res = {'n_ref': len(rid), 'n_query': len(qid), 'chance': 100 / len(cls), 'acc_1nn': acc1, 'acc_5nn': acc5,
		   'acc_softweight_p10': accb, 'eff_nb_query_mean': float(effQ.mean()),
		   'dist_same_class_median': float(np.median(same)), 'dist_other_class_median': float(np.median(other)),
		   'rr_asym_max': asym, 'rr_diag_max': diag,
		   'trim_frames_ref': [int(lr_.min()), float(np.median(lr_)), int(lr_.max())],
		   'trim_frames_query': [int(lq.min()), float(np.median(lq)), int(lq.max())], 'seconds': time.time() - t00}
	json.dump(res, open(f'{OUT}/dtw.json', 'w'), indent=1)
	log(json.dumps(res))


def mode_wsj0():
	from ssamba_spatial_pretrain import TarMicSigDataset
	ds = TarMicSigDataset(TAR, 'pretrain', 50000)
	rng = np.random.default_rng(QSEED)
	nb, B, S = (2, 32, 64) if SMOKE else (20, 128, 256)
	perm = rng.permutation(len(ds))
	q = {'all': [], 'same': [], 'cross': []}
	kept, tot, eff_pre, eff_post, smass, t_dtw, npairs = 0, 0, [], [], [], 0.0, 0
	for b in range(nb):
		segs, clip = [], []
		for ci, k in enumerate(perm[b * B:(b + 1) * B]):
			sig = ds[int(k)]
			m = dm.mid_channel(sig)
			f = dm.mfcc13(m)
			assert f.shape[0] == dm.FB_FRAMES, f.shape
			for (c0, f0, f1, ok) in dm.clip_windows(m):
				tot += 1
				if ok:
					kept += 1; segs.append(dm.cmvn_unit(f[f0:f1])); clip.append(ci)
		sel = rng.choice(len(segs), min(S, len(segs)), replace=False)
		segs = [segs[i] for i in sel]; clip = np.array([clip[i] for i in sel])
		n = len(segs)
		t0 = time.time()
		Dm = dm.dtw_matrix(segs, segs, chunk=n * n).numpy()
		t_dtw += time.time() - t0; npairs += n * n
		off = ~np.eye(n, dtype=bool); sc = (clip[:, None] == clip[None]) & off
		q['all'].append(Dm[off]); q['same'].append(Dm[sc]); q['cross'].append(Dm[off & ~sc])
		Dt = torch.from_numpy(Dm)
		W = dm.perplexity_targets_masked(Dt, PERP, torch.from_numpy(off))
		eff_pre.append(dm.eff_neighbours(W).numpy())
		scT = torch.from_numpy(sc)
		smass.append((W * scT).sum(1).numpy())
		W2 = W.masked_fill(scT, 0.0); W2 = W2 / W2.sum(1, keepdim=True).clamp_min(1e-30)
		eff_post.append(dm.eff_neighbours(W2).numpy())
		log(f'batch {b}: windows kept {len(sel)} of pool, same-clip mass {smass[-1].mean():.3f}, eff {eff_pre[-1].mean():.1f} -> {eff_post[-1].mean():.1f}')
	qs = [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99]
	E1, E2, SM = map(np.concatenate, (eff_pre, eff_post, smass))
	res = {'batches': nb, 'clips_per_batch': B, 'S': S, 'kept_fraction': kept / tot, 'windows_total': tot,
		   'dist_quantiles': {k: dict(zip(map(str, qs), np.quantile(np.concatenate(v), qs).round(4).tolist())) for k, v in q.items() if sum(map(len, v))},
		   'eff_nb_pre_mask': [float(E1.mean()), float(np.percentile(E1, 10)), float(np.percentile(E1, 90))],
		   'eff_nb_post_mask': [float(E2.mean()), float(np.percentile(E2, 10)), float(np.percentile(E2, 90))],
		   'same_clip_mass_pre_mask': [float(SM.mean()), float(np.percentile(SM, 90))],
		   'frac_rows_same_clip_mass_gt_0.5': float((SM > 0.5).mean()),
		   'cpu_dtw_seconds_per_batch': t_dtw / nb, 'pairs_per_batch': npairs / nb, 'seconds': time.time() - t00}
	json.dump(res, open(f'{OUT}/wsj0.json', 'w'), indent=1)
	log(json.dumps(res))


def mode_lr():
	sys.path.insert(0, os.path.expanduser('~/SAC-SAR-SSL/scripts/cue_atlas'))
	from label_relevance import wins
	from sklearn.linear_model import LogisticRegressionCV
	from sklearn.preprocessing import StandardScaler
	CS, CV, MAXIT = (np.logspace(-3, 2, 3), 2, 200) if SMOKE else (np.logspace(-3, 2, 8), 5, 3000)

	def lr(A, ya, B, yb):  # = speech_headroom/headroom.py lr()
		sc = StandardScaler().fit(A)
		m = LogisticRegressionCV(Cs=CS, cv=CV, max_iter=MAXIT, n_jobs=-1).fit(sc.transform(A), ya)
		return float((m.predict(sc.transform(B)) == yb).mean()) * 100, float(np.ravel(m.C_)[0])

	z = np.load(f'{OUT}/dtw.npz')
	yr, yq = z['yr'], z['yq']
	res = {'dtw': json.load(open(f'{OUT}/dtw.json'))}
	for base in ('c2', 'gramt'):
		Er = np.load(f'{ATLAS}/pemb_{base}_speech_sc2_ref.npy').astype(np.float64)
		Eq = np.load(f'{OUT}/qemb_{base}.npy').astype(np.float64)
		if SMOKE:
			Er = Er[::15]
		assert len(Er) == len(yr) and len(Eq) == len(yq), (Er.shape, Eq.shape)
		k = Er.std(0) > 0; Er, Eq = Er[:, k], Eq[:, k]
		Ar, Aq = wins(Er, Eq); b = lr(Ar, yr, Aq, yq)
		r = {'dim': int(Er.shape[1]), 'acc_base': b[0], 'C_base': b[1]}
		for name, (Sr, Sq) in (('nn1_score', (z['scoreR'], z['scoreQ'])), ('p10_mass', (z['massR'], z['massQ']))):
			Ar, Aq = wins(np.hstack([Er, Sr]), np.hstack([Eq, Sq])); f = lr(Ar, yr, Aq, yq)
			r[name] = {'acc': f[0], 'dacc': f[0] - b[0], 'C': f[1]}
			log(f'{base} base {b[0]:.1f} + {name} {f[0]:.1f} (Δ {f[0] - b[0]:+.1f})')
		res[base] = r
	for name, (Sr, Sq) in (('nn1_score', (z['scoreR'], z['scoreQ'])), ('p10_mass', (z['massR'], z['massQ']))):
		Ar, Aq = wins(Sr, Sq); res[f'alone_{name}'] = lr(Ar, yr, Aq, yq)[0]
	d = res['dtw']
	g1 = d['acc_1nn'] >= 3 * d['chance']; g2 = res['c2']['nn1_score']['dacc'] >= 3.0
	res['gate'] = {'dtw_1nn_ge_3x_chance': bool(g1), 'c2_dacc_ge_3': bool(g2), 'PASS': bool(g1 and g2),
				   'threshold_1nn': 3 * d['chance'], 'gramt_dacc_context': res['gramt']['nn1_score']['dacc']}
	json.dump(res, open(f'{OUT}/lr.json', 'w'), indent=1)
	json.dump(res['gate'], open(f'{OUT}/gate.json', 'w'), indent=1)
	log('GATE', json.dumps(res['gate']))


def mode_test():
	""" batched anti-diagonal DTW == naive O(nm) loop (symmetric2, band, /(n+m)) on random sequences """
	import math
	g = torch.Generator().manual_seed(0)
	seqs = [dm.cmvn_unit(torch.randn(int(torch.randint(5, 40, (1,), generator=g)), 13, generator=g)) for _ in range(24)]

	def naive(a, b):
		n, m = a.shape[0], b.shape[0]; r = max(math.ceil(dm.BAND * max(n, m)), abs(n - m))
		c = 1 - a @ b.T; D = np.full((n + 1, m + 1), np.inf); D[0, 0] = 0
		for i in range(n):
			for j in range(m):
				if abs(i - j) <= r:
					x = float(c[i, j]); D[i + 1, j + 1] = min(D[i, j + 1] + x, D[i + 1, j] + x, D[i, j] + 2 * x)
		return D[n, m] / (n + m)
	M = dm.dtw_matrix(seqs, seqs, chunk=100).numpy()
	N = np.array([[naive(a, b) for b in seqs] for a in seqs])
	err = float(np.abs(M - N).max()); print(f'[test] max |batched - naive| = {err:.2e}; diag max {np.abs(np.diag(M)).max():.2e}', flush=True)
	assert err < 1e-4
	B = dm.dtw_matrix_block(seqs, seqs, na=5, nb=7).numpy()
	eb = float(np.abs(B - N).max()); print(f'[test] max |block - naive| = {eb:.2e}', flush=True)
	assert eb < 1e-4


if __name__ == '__main__':
	{'test': mode_test, 'dtw': mode_dtw, 'wsj0': mode_wsj0, 'lr': mode_lr, 'draw': lambda: print(len(draw()[2]))}[sys.argv[1]]()
