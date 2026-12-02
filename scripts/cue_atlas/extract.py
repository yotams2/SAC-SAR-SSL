""" Cue atlas (Yotam 2026-12-02 23:20): hand-crafted features (features.py) for every clip set, CPU, multiprocessing.
	Sets (out: /scratch200/yotams2/SAC-SAR-SSL/exp/cue_atlas/feats_<set>.npz: X (N, F) float64, names, ids, labels):
	  spatial_train  4,000 of the 25,600 spatial-probe train clips (16 per room x 250 rooms, seeded 0; fit)
	  spatial_test   all 4,000 spatial-probe test clips (score); labels TDOA, T60 (= T60_edc), DRR, C50,
	                 ABS (= 0.161 V / S / T60_edc with S = the half surface, exactly as dataset.py)
	  speech_<task>_{ref,query}  the binaural speech-probe draws (pretrain_probe.draw_subsets, seed 0, the probe's own
	                 sizes; ref = fit, query = score); labels = class ids
	  mono_<task>_{ref,query}    the SAME draws mapped to CLEAN mono (fixed mono protocol; spectral + level families only)
	  pretrain4k     4,000 clips of the 1x 'pretrain' split (seeded 0), whole clip; pretrain4k_h{1,2}: its two halves
	Nominal mic spacing for the CDR = median over 400 spatial-train infos (array is planar_linear, scaled per room).
	argv: set name(s) or 'all'. """
import glob, json, os, sys, time
from multiprocessing import Pool
import numpy as np, soundfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F

X = '/scratch200/yotams2/SAC-SAR-SSL/data/MicSig/simu_ds'
OUT = '/scratch200/yotams2/SAC-SAR-SSL/exp/cue_atlas'
TAR = '/scratch200/yotams2/SAC-SAR-SSL/data/MicSig/simu_pretrain.tar'
os.makedirs(OUT, exist_ok=True)


def spatial_files(stage):
	return sorted(f for f in glob.glob(f'{X}/{stage}/R*/*.wav') if not f.endswith('_dp.wav'))


def mic_dist():
	p = os.path.join(OUT, 'mic_dist.json')
	if os.path.exists(p):
		return json.load(open(p))['median']
	fs = spatial_files('train'); rs = np.random.RandomState(0)
	d = [np.linalg.norm(np.diff(np.load(f.replace('.wav', '_info.npz'))['mic_pos'], axis=0)) for f in rs.choice(fs, 400, replace=False)]
	r = {'median': float(np.median(d)), 'p5': float(np.percentile(d, 5)), 'p95': float(np.percentile(d, 95)), 'n': 400}
	json.dump(r, open(p, 'w'), indent=1)
	return r['median']


def spatial_labels(f):
	i = dict(np.load(f.replace('.wav', '_info.npz')))
	r = i['room_sz']; vol = r[0] * r[1] * r[2]; sur = r[0] * r[1] + r[0] * r[2] + r[1] * r[2]
	return [float(i['TDOA']), float(i['T60_edc']), float(i['DRR']), float(i['C50']), float(0.161 * vol / sur / i['T60_edc'])]


MD = None


def _init(md):
	global MD
	MD = md


def _remap(path):
	""" probe draws carry RunAI paths: map them as the probe does (sac-ssamba data_paths.remap_wav_path) """
	sys.path.insert(0, os.path.expanduser('~/sac-ssamba/src'))
	from data_paths import remap_wav_path
	return remap_wav_path(path)


def _bin(job):
	path, sl = job
	x, sr = soundfile.read(_remap(path))
	assert sr == 16000, (path, sr)
	if sl is not None:
		x = x[sl[0]:sl[1]]
	return F.clip_features(x, MD)


def _mono(path):
	x, sr = soundfile.read(_remap(path))
	if x.ndim > 1:
		x = x.mean(1)
	assert sr == 16000, (path, sr)
	return F.mono_features(x)


def _tar_clip(job):
	off, size, sl = job
	import io
	with open(TAR, 'rb') as fh:
		fh.seek(off); x, sr = soundfile.read(io.BytesIO(fh.read(size)))
	if sl is not None:
		x = x[sl[0]:sl[1]]
	return F.clip_features(x, MD)


def run(fn, jobs, md, n):
	t0 = time.time()
	with Pool(n, _init, (md,)) as p:
		rows = p.map(fn, jobs, chunksize=8)
	names = sorted(set().union(*rows))
	Xm = np.array([[r.get(k, np.nan) for k in names] for r in rows], dtype=np.float64)
	print(f'  {len(rows)} clips x {len(names)} features in {time.time() - t0:.0f}s; NaN fraction {np.isnan(Xm).mean():.4f}', flush=True)
	return Xm, names


def save(name, Xm, names, ids, labels, label_names):
	np.savez(os.path.join(OUT, f'feats_{name}.npz'), X=Xm, names=np.array(names), ids=np.array(ids),
			 labels=np.asarray(labels), label_names=np.array(label_names), families=np.array([F.family(k) for k in names]))
	print(f'[saved] {name}: {Xm.shape}', flush=True)


def speech_draws(audio):
	sys.path.insert(0, os.path.expanduser('~/sac-ssamba/src')); sys.path.insert(0, os.path.expanduser('~/sac-ssamba/src/binaural_dual_stream_sac'))
	import pretrain_probe as pp
	S = '/scratch200/yotams2/sac-ssamba/data'
	return pp.draw_subsets(S, pp.DEFAULT_LABEL_CSV, ('sc2', 'sid', 'iemocap'), audio, 0, 30, 200, 8, 4, None, pp.DEFAULT_IEMOCAP_META, 1, 250)


def main():
	want = sys.argv[1:] or ['all']
	n = int(os.environ.get('SLURM_CPUS_PER_TASK', 8))
	md = mic_dist(); print(f'[cdr] nominal mic spacing {md:.4f} m', flush=True)
	allw = 'all' in want
	if allw or 'spatial' in want:
		fs = spatial_files('train'); rooms = sorted({os.path.basename(os.path.dirname(f)) for f in fs}); rs = np.random.RandomState(0)
		sel = []
		for r in rooms:
			rf = [f for f in fs if f'/{r}/' in f]; sel += list(rs.choice(rf, min(16, len(rf)), replace=False))
		sel = sorted(sel)[:4000] if len(sel) > 4000 else sorted(sel)
		for name, files in (('spatial_train', sel), ('spatial_test', spatial_files('test'))):
			print(f'[{name}] {len(files)} clips', flush=True)
			Xm, names = run(_bin, [(f, None) for f in files], md, n)
			save(name, Xm, names, files, [spatial_labels(f) for f in files], ['TDOA', 'T60', 'DRR', 'C50', 'ABS'])
	if allw or 'speech' in want:
		for audio, fn, pre in (('binaural', _bin, 'speech'), ('mono', _mono, 'mono')):
			jobs = speech_draws(audio)
			for task, (ref, query, _) in jobs.items():
				for part, items in (('ref', ref), ('query', query)):
					name = f'{pre}_{task}_{part}'; print(f'[{name}] {len(items)} clips', flush=True)
					args = [(p, None) for p, _ in items] if audio == 'binaural' else [p for p, _ in items]
					Xm, names = run(fn, args, md, n)
					save(name, Xm, names, [p for p, _ in items], [l for _, l in items], [task])
	if allw or 'pretrain' in want:
		sys.path.insert(0, os.path.expanduser('~/SAC-SAR-SSL/code'))
		import ssamba_spatial_pretrain as P  # tar index only (the module imports torch at top level)
		idx = P.tar_index(TAR)
		names = sorted((n_ for n_ in idx if n_.startswith('pretrain/') and not n_.endswith('_dp.wav')), key=lambda s: int(os.path.basename(s)[:-4]))
		pick = sorted(np.random.RandomState(0).choice(len(names), 4000, replace=False).tolist())
		ns = 65792; h = ns // 2
		for suf, sl in (('', None), ('_h1', (0, h)), ('_h2', (h, 2 * h))):
			name = 'pretrain4k' + suf; print(f'[{name}]', flush=True)
			Xm, nm = run(_tar_clip, [(*idx[names[i]], sl) for i in pick], md, n)
			save(name, Xm, nm, pick, np.zeros(len(pick)), ['none'])


if __name__ == '__main__':
	main()
