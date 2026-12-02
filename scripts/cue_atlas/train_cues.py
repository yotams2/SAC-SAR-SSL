""" Cue atlas (Yotam 2026-12-02 23:20 / 12-03 00:00): the TRAINING-CODE cues per clip, for every atlas set.
	sac5_<cue>: the 5 SAC cues of ipd16_sac exactly as in training (ssamba_spatial_pretrain.stft_reim -> normalised,
	  band-limited reim -> at_module.spatial_features_from_stft(sample_rate 16000, default max_ipd_freq)), on the whole clip,
	  z-normed with ipd16_sac's logged feature_stats: clamp((v - mean) / (3 std + 1e-6), -1, 1) (what the SAC loss sees).
	eg18_<group>_<k>: the 18 eGeMAPS-style cues of the mono eg18 / C4 runs (sac-ssamba extract_acoustic_features, features
	  'f0_mean,...,flux_cov', normalize=False) on mid = (L + R) / 2 with DC removed (clean mono: the mono signal, DC
	  removed), normalised with eg18_stats.json mean / std: clamp((x - mean) / (3 std + 1e-6), -1, 1).
	Binaural sets get both; mono_* sets get eg18 only. Raw (un-normalised) values are saved too (Xraw).
	Out: exp/cue_atlas/tcues_<set>.npz (X, Xraw, names, ids [same order as feats_<set>.npz, asserted], clipnum for pretrain4k*).
	argv: set names or 'all'. CPU, one torch thread per worker. """
import io, json, os, sys, time
from multiprocessing import Pool
import numpy as np, soundfile
D = '/scratch200/yotams2/SAC-SAR-SSL/exp/cue_atlas'
TAR = '/scratch200/yotams2/SAC-SAR-SSL/data/MicSig/simu_pretrain.tar'
EG = '/scratch200/yotams2/SAC-SAR-SSL/exp/eg18_cues/eg18_stats.json'
FEATURES = 'f0_mean,f0_var,voiced_len,formant_stats,mfcc,hnr,loudness_cov,centroid,flux,flux_cov'
STATS = {'coherence_low': (0.817909, 0.067358), 'coherence_mid': (0.514616, 0.135593),
		 'coherence_high': (0.355603, 0.071664), 'gcc_phat_max': (0.154874, 0.062656), 'tdoa': (0.000016, 0.000212)}
SAC = ['coherence_low', 'coherence_mid', 'coherence_high', 'gcc_phat_max', 'tdoa']
G = None


def _init():
	global G
	import torch
	torch.set_num_threads(1)
	sys.path.insert(0, os.path.expanduser('~/SAC-SAR-SSL/code')); sys.path.insert(0, os.path.expanduser('~/sac-ssamba/src'))
	import ssamba_spatial_pretrain as P
	from sac.acoustic_features import extract_acoustic_features
	from data_paths import remap_wav_path
	G = dict(torch=torch, P=P, eg=extract_acoustic_features, remap=remap_wav_path,
			 stft=P.at_module.STFT(win_len=P.WIN_LEN, win_shift_ratio=P.WIN_SHIFT_RATIO, nfft=P.NFFT))


def _read(src):
	kind, a, b = src
	if kind == 'tar':
		with open(TAR, 'rb') as fh:
			fh.seek(a[0]); x, sr = soundfile.read(io.BytesIO(fh.read(a[1])), dtype='float32')
		if b is not None:
			x = x[b[0]:b[1]]
	else:
		x, sr = soundfile.read(G['remap'](a), dtype='float32')
	assert sr == 16000
	return x


def _one(job):
	src, binaural = job
	torch, P = G['torch'], G['P']
	x = _read(src)
	with torch.no_grad():
		if binaural:
			sig = torch.from_numpy(np.ascontiguousarray(x[:, :2])).unsqueeze(0)  # (1, N, 2)
			_, reim = P.stft_reim(G['stft'], sig)
			f = P.at_module.spatial_features_from_stft(torch.view_as_complex(reim.contiguous()), sample_rate=P.FS)
			sac = [float(f[k].float().reshape(-1)[0]) for k in SAC]
			mid = 0.5 * (sig[..., 0] + sig[..., 1])
		else:
			sac = []
			m = x if x.ndim == 1 else x.mean(1)
			mid = torch.from_numpy(np.ascontiguousarray(m)).unsqueeze(0)
		mid = mid - mid.mean(1, keepdim=True)
		eg = G['eg'](mid.float(), 16000, feature_stats=None, features_list=FEATURES, normalize=False).reshape(-1).numpy().astype(np.float64)
	return np.array(sac + eg.tolist())


def eg_names():
	st = json.load(open(EG)); nm = [None] * 18
	for g, idx in st['groups'].items():
		for k, i in enumerate(idx):
			nm[i] = f'eg18_{g}_{k}'
	return nm, np.array(st['mean']), np.array(st['std'])


def main():
	want = sys.argv[1:] or ['all']
	n = int(os.environ.get('SLURM_CPUS_PER_TASK', 8))
	egn, egm, egs = eg_names()
	sets = sorted(f[6:-4] for f in os.listdir(D) if f.startswith('feats_') and f.endswith('.npz'))
	if 'all' not in want:
		sets = [s for s in sets if s in want]
	idx = None
	for s in sets:
		z = np.load(f'{D}/feats_{s}.npz', allow_pickle=True); ids = list(z['ids'])
		binaural = not s.startswith('mono_'); extra = {}
		if s.startswith('pretrain4k'):
			if idx is None:
				sys.path.insert(0, os.path.expanduser('~/SAC-SAR-SSL/code'))
				import ssamba_spatial_pretrain as P
				idx = P.tar_index(TAR)
				names = sorted((k for k in idx if k.startswith('pretrain/') and not k.endswith('_dp.wav')), key=lambda q: int(os.path.basename(q)[:-4]))
			pick = sorted(np.random.RandomState(0).choice(len(names), 4000, replace=False).tolist())
			assert [int(i) for i in ids] == pick, 'pretrain4k picks differ from extract.py'
			h = 65792 // 2; sl = {'pretrain4k': None, 'pretrain4k_h1': (0, h), 'pretrain4k_h2': (h, 2 * h)}[s]
			jobs = [(('tar', idx[names[i]], sl), True) for i in pick]
			extra['clipnum'] = np.array([int(os.path.basename(names[i])[:-4]) for i in pick])
		else:
			jobs = [(('path', str(p), None), binaural) for p in ids]
		lim = int(os.environ.get('ATLAS_SMOKE', 0))
		if lim:
			jobs = jobs[:lim]
		t0 = time.time()
		with Pool(n, _init) as p:
			R = np.stack(p.map(_one, jobs, chunksize=4))
		nm = ([f'sac5_{k}' for k in SAC] if binaural else []) + egn
		mu = np.array(([STATS[k][0] for k in SAC] if binaural else []) + egm.tolist())
		sd = np.array(([STATS[k][1] for k in SAC] if binaural else []) + egs.tolist())
		X = np.clip((R - mu) / (3 * sd + 1e-6), -1, 1)
		if lim:
			print(f'[smoke] {s}: {R.shape} {time.time() - t0:.1f}s', dict(zip(nm, np.round(R[0], 4).tolist())), flush=True)
			continue
		np.savez(f'{D}/tcues_{s}.npz', X=X, Xraw=R, names=np.array(nm), ids=np.array(ids), **extra)
		print(f'[saved] tcues_{s}: {X.shape} in {time.time() - t0:.0f}s; non-finite {int((~np.isfinite(R)).sum())}; '
			  f'clamp frac {np.round((np.abs(X) >= 1).mean(0), 3).tolist()}', flush=True)


if __name__ == '__main__':
	main()
