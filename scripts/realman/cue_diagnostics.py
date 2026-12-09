"""RealMAN cue diagnostics (Yotam ~12:15 12-09; rules pre-registered decisions 2026-12-09 12:19, 8f0817b). CPU only.
TRAINING scenes only (the RealMAN pretrain tar's 'pretrain' split = official TRAIN utterances of 21 train scenes + 9
training-scene noises); sim reference = the 1x set (simu_pretrain.tar pretrain/). Cues = the trainer's SAC-5 path exactly
(ssamba_spatial_pretrain.stft_reim + sac_cue_table / sac_feature_stats, copied here so mamba is not imported).
usage: python cue_diagnostics.py RM_TAR SHARD_DIR SIM_TAR SIM_INFO_PKL SAC1X_NORM_STATS OUT_JSON [N 25600] [SEED 20261209]
"""
import io, json, math, os, pickle, sys, tarfile, time
import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.expanduser('~/SAC-SAR-SSL/code'))
import common.utils_module as at_module  # noqa: E402

FS = 16000
WIN_LEN, NFFT, WIN_SHIFT_RATIO = 512, 512, 0.5
FRE_RANGE = range(1, NFFT // 2 + 1)
SAC = ['coherence_low', 'coherence_mid', 'coherence_high', 'gcc_phat_max', 'tdoa']
SIGMA, BS, NB = 0.613, 128, 200
# Yotam 12-09 ~15:15 (labels-only exclusion): clips whose labels fail step 0b are excluded from every LABEL-based metric
# (cue reliability); they stay in the audio (positions, eta^2, SAC targets = what training sees).
LABEL_BAD_SCENES = {'Car-Electric', 'Car-Gasoline'}  # el / dist = -10000 sentinel, inconsistent azimuth frame
LABEL_BAD_STEM = ('_GYM_P0011_',)  # Gym session P0011: measured TDOA inconsistent with its label


def label_ok(scene, stem):
	return scene not in LABEL_BAD_SCENES and not any(k in stem for k in LABEL_BAD_STEM)
torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))


def stft_reim(stft_mod, sig, eps=1e-6):  # = ssamba_spatial_pretrain.stft_reim
	stft = stft_mod(signal=sig).permute(0, 3, 1, 2)
	mag = torch.abs(stft[:, 0:1])
	mean_value = mag.reshape(mag.shape[0], -1).mean(dim=1)[:, None, None, None]
	stft_n = stft / (mean_value + eps)
	reim = torch.view_as_real(stft_n)[:, :, FRE_RANGE]
	return stft, reim


def tar_index(tar):
	cache = tar + '.index.json'
	if os.path.isfile(cache):
		return {k: tuple(v) for k, v in json.load(open(cache)).items()}
	idx = {}
	with tarfile.open(tar, 'r:') as tf:
		for m in tf:
			if m.isfile() and m.name.endswith('.wav'):
				idx[m.name] = (m.offset_data, m.size)
	return idx


def read_wavs(tar, names, idx):
	out = []
	with open(tar, 'rb') as fh:
		for n in names:
			off, size = idx[n]
			fh.seek(off)
			x, sr = sf.read(io.BytesIO(fh.read(size)), dtype='float32')
			assert sr == FS and x.shape == (65792, 2), (n, sr, x.shape)
			out.append(x)
	return np.stack(out)


def cue_table(tar, names, idx, stft_mod):
	rows = []
	for s in range(0, len(names), 256):
		sig = torch.from_numpy(read_wavs(tar, names[s:s + 256], idx))
		with torch.no_grad():
			_, reim = stft_reim(stft_mod, sig)
			f = at_module.spatial_features_from_stft(torch.view_as_complex(reim.contiguous()), sample_rate=FS)
		rows.append(torch.stack([f[k].float() for k in SAC], 1).numpy())
		if s % 5120 == 0:
			print(f'[cues] {os.path.basename(tar)} {s} / {len(names)}', flush=True)
	return np.concatenate(rows)


def feature_stats(tar, names_all, idx, stft_mod, seed=1):
	""" = sac_feature_stats on the trainer's stat_loader (shuffle, Generator seed 1, bs 128, first 50 batches). """
	perm = torch.randperm(len(names_all), generator=torch.Generator().manual_seed(seed)).tolist()
	coll = {}
	for b in range(50):  # the trainer's loader simply ends early on a small set
		names = [names_all[i] for i in perm[b * BS:(b + 1) * BS]]
		if not names:
			break
		sig = torch.from_numpy(read_wavs(tar, names, idx))
		with torch.no_grad():
			stft, _ = stft_reim(stft_mod, sig)
			f = at_module.spatial_features_from_stft(stft, FS, max_ipd_freq=1500.0)
		for k in SAC:
			coll.setdefault(k, []).append(f[k].float())
	return {k: {'mean': torch.cat(v).mean().item(), 'std': torch.cat(v).std().item()} for k, v in coll.items()}


def r2s(cue, lab):
	sst = np.sum((lab - lab.mean()) ** 2)
	raw = 1 - np.sum((cue - lab) ** 2) / sst
	lin = float(np.corrcoef(cue, lab)[0, 1] ** 2)
	return float(raw), lin


def eta2(x, g):
	m = x.mean()
	sst = np.sum((x - m) ** 2)
	ssb = sum(np.sum(g == u) * (x[g == u].mean() - m) ** 2 for u in np.unique(g))
	return float(ssb / sst)


def target_shares(C, stats, groups, rng):
	""" 200 batches x 128 (random partition), trainer's w_norm; share of off-diagonal mass on same-group pairs vs pair share. """
	N = len(C)
	mu = np.array([stats[k]['mean'] for k in SAC]); sd = np.array([stats[k]['std'] for k in SAC])
	Cn = np.clip((C - mu) / (3 * sd + 1e-6), -1, 1)
	nb = min(NB, N // BS)
	perm = rng.permutation(N)[:nb * BS].reshape(nb, BS)
	res = {k: [0.0, 0.0] for k in groups}  # mass, pair count
	tot_mass, tot_pairs = 0.0, 0
	eff = []
	for b in perm:
		c = torch.from_numpy(Cn[b])
		w = torch.exp(-(torch.cdist(c, c) / SIGMA) ** 2).numpy()
		np.fill_diagonal(w, 0)
		wn = w / (w.sum(1, keepdims=True) + 1e-8)
		off = ~np.eye(BS, dtype=bool)
		tot_mass += wn.sum(); tot_pairs += off.sum()
		eff.append(float(np.mean(1 / np.sum(wn ** 2, 1))))  # effective number of positives per anchor
		for k, g in groups.items():
			gb = g[b]
			same = (gb[:, None] == gb[None, :]) & off
			res[k][0] += wn[same].sum(); res[k][1] += same.sum()
	out = {k: dict(mass_share=float(m / tot_mass), pair_share=float(p / tot_pairs), ratio=float((m / tot_mass) / (p / tot_pairs)) if p else None)
	       for k, (m, p) in res.items()}
	out['eff_positives_per_anchor_mean'] = float(np.mean(eff))
	out['n_batches'] = int(nb)
	return out


def cluster_az(az, gap=2.0):
	""" circular single-linkage on sorted azimuths: new cluster where the gap to the previous one > gap deg. -> labels """
	o = np.argsort(az); a = np.asarray(az)[o]
	lab = np.zeros(len(a), int)
	for i in range(1, len(a)):
		lab[i] = lab[i - 1] + (a[i] - a[i - 1] > gap)
	if len(a) > 1 and (a[0] + 360 - a[-1]) <= gap and lab[-1] != 0:  # wrap-around joins last and first cluster
		lab[lab == lab[-1]] = 0
	out = np.empty(len(a), int); out[o] = lab
	return out


def main(rm_tar, shard_dir, sim_tar, sim_pkl, sac1x_stats, out, N=25600, seed=20261209):
	N, seed = int(N), int(seed)
	t0 = time.time()
	stft_mod = at_module.STFT(win_len=WIN_LEN, win_shift_ratio=WIN_SHIFT_RATIO, nfft=NFFT)
	R = {}
	# ---------------- RealMAN: labels + positions
	lab = {}
	for fn in sorted(os.listdir(shard_dir)):
		if fn.startswith('train_') and fn.endswith('.tar'):
			with tarfile.open(os.path.join(shard_dir, fn)) as tf:
				for m in tf:
					if m.name == 'meta.jsonl':
						for l in tf.extractfile(m).read().decode().splitlines():
							if l.strip():
								d = json.loads(l); lab[d['stem']] = d
	pos = {}
	R['positions'] = {}
	by_scene = {}
	for st, d in lab.items():
		by_scene.setdefault(d['scene'], []).append(st)
	for sc, stems in sorted(by_scene.items()):
		cl = cluster_az([lab[s]['az'] for s in stems])
		for s, c in zip(stems, cl):
			pos[s] = f'{sc}#{c}'
		cnt = np.bincount(cl)
		R['positions'][sc] = dict(n_utts=len(stems), n_positions=int(len(cnt)), utts_per_position_min_med_max=[int(cnt.min()), float(np.median(cnt)), int(cnt.max())],
		                          az_range=[float(min(lab[s]['az'] for s in stems)), float(max(lab[s]['az'] for s in stems))])
	meta = [json.loads(l) for l in open(rm_tar + '.meta.jsonl') if l.strip()]
	meta = [m for m in meta if m['split'] == 'pretrain']
	ridx = tar_index(rm_tar)
	rng = np.random.default_rng(seed)
	sel = np.sort(rng.choice(len(meta), N, replace=False))
	rm_names = [f"pretrain/{meta[i]['i']}.wav" for i in sel]
	rm_scene = np.array([meta[i]['scene'] for i in sel])
	rm_pos = np.array([pos[meta[i]['stem']] for i in sel])
	rm_lab = np.array([lab[meta[i]['stem']]['tdoa_s'] for i in sel])
	rm_ok = np.array([label_ok(meta[i]['scene'], meta[i]['stem']) for i in sel])
	clips_per_pos = {}
	for m in meta:
		clips_per_pos[pos[m['stem']]] = clips_per_pos.get(pos[m['stem']], 0) + 1
	for sc in R['positions']:
		v = np.array([c for p, c in clips_per_pos.items() if p.startswith(sc + '#')])
		R['positions'][sc]['pretrain_clips'] = int(v.sum()) if len(v) else 0
		R['positions'][sc]['clips_per_position_min_med_max'] = [int(v.min()), float(np.median(v)), int(v.max())] if len(v) else None
	print(f'[rm] {len(lab)} labelled train utterances, {len(set(pos.values()))} positions; computing cues', flush=True)
	C_rm = cue_table(rm_tar, rm_names, ridx, stft_mod)
	all_rm = sorted((n for n in ridx if n.startswith('pretrain/')), key=lambda n: int(os.path.basename(n)[:-4]))
	st_rm = feature_stats(rm_tar, all_rm, ridx, stft_mod)
	# ---------------- sim
	items = sorted(pickle.load(open(sim_pkl, 'rb'))['pretrain'], key=lambda t: t[0])
	ssel = np.sort(np.random.default_rng(seed).choice(len(items), N, replace=False))
	sidx = tar_index(sim_tar)
	sim_names = [f'pretrain/{items[i][0]}.wav' for i in ssel]
	info = [items[i][1] for i in ssel]
	sim_lab = np.array([float(np.ravel(c['TDOA'])[0]) for c in info])
	room = np.array(['|'.join(f'{v:.4f}' for v in np.ravel(c['room_sz']).astype(float)) + f"|{float(np.ravel(c['T60_specify'])[0]):.4f}" for c in info])
	t60 = np.array([float(np.ravel(c['T60_specify'])[0]) for c in info])
	vol = np.array([float(np.prod(np.ravel(c['room_sz']).astype(float))) for c in info])
	qb = lambda x, n: np.searchsorted(np.quantile(x, np.linspace(0, 1, n + 1)[1:-1]), x, side='right')
	proxy = np.array([f'{a}_{b}' for a, b in zip(qb(t60, 4), qb(vol, 3))])
	all_room_ids = ['|'.join(f'{v:.4f}' for v in np.ravel(c['room_sz']).astype(float)) + f"|{float(np.ravel(c['T60_specify'])[0]):.4f}" for _, c in items]
	R['sim_rooms'] = dict(clips_1x=len(items), distinct_rooms_1x=len(set(all_room_ids)), distinct_rooms_sample=int(len(set(room))))
	print(f"[sim] rooms: {R['sim_rooms']}; computing cues", flush=True)
	C_sim = cue_table(sim_tar, sim_names, sidx, stft_mod)
	st_sim = json.load(open(sac1x_stats))['sac_feature_stats']
	# ---------------- (1) reliability
	R['label_tdoa_us'] = dict(rm_mean=float(rm_lab.mean() * 1e6), rm_std=float(rm_lab.std() * 1e6), sim_mean=float(sim_lab.mean() * 1e6), sim_std=float(sim_lab.std() * 1e6))
	R['reliability'] = {}
	R['label_excluded'] = dict(n=int((~rm_ok).sum()), scenes=sorted(set(rm_scene[~rm_ok])), rule='Car-Electric / Car-Gasoline, Gym P0011 (Yotam 12-09 ~15:15)')
	for nm, C, L in (('realman', C_rm[rm_ok], rm_lab[rm_ok]), ('sim', C_sim, sim_lab)):
		d = {}
		raw, lin = r2s(C[:, 4], L)
		sl, ic = np.polyfit(C[:, 4], L, 1)
		e_flip, e_fit = np.abs(-C[:, 4] - L), np.abs(sl * C[:, 4] + ic - L)
		d['tdoa'] = dict(r2_raw=raw, r2_lin=lin, r2_raw_signflip=r2s(-C[:, 4], L)[0], fit_slope=float(sl), fit_intercept_us=float(ic * 1e6),
		                 mae_us=float(np.mean(np.abs(C[:, 4] - L)) * 1e6),
		                 mae_signflip_us=float(e_flip.mean() * 1e6), median_ae_signflip_us=float(np.median(e_flip) * 1e6),
		                 within1_16k_signflip=float(np.mean(e_flip < 1 / FS)), mae_linfit_us=float(e_fit.mean() * 1e6))
		for j, k in enumerate(SAC[:4]):
			d[k] = dict(r2_lin=r2s(C[:, j], L)[1])
		R['reliability'][nm] = d
	R['reliability']['realman_per_scene'] = {}
	for sc in sorted(set(rm_scene)):
		m = (rm_scene == sc) & rm_ok
		if m.sum() < 3:
			R['reliability']['realman_per_scene'][sc] = dict(n=int(m.sum()), excluded='labels fail step 0b')
			continue
		raw, lin = r2s(C_rm[m, 4], rm_lab[m]) if m.sum() > 2 and rm_lab[m].std() > 0 else (None, None)
		ef = np.abs(-C_rm[m, 4] - rm_lab[m])
		R['reliability']['realman_per_scene'][sc] = dict(n=int(m.sum()), r2_raw_signflip=r2s(-C_rm[m, 4], rm_lab[m])[0] if rm_lab[m].std() > 0 else None, r2_lin=lin,
		                                                mae_signflip_us=float(ef.mean() * 1e6), within1_16k_signflip=float(np.mean(ef < 1 / FS)),
		                                                label_std_us=float(rm_lab[m].std() * 1e6))
	# ---------------- (2) eta^2 + targets
	R['eta2'] = {'realman_scene': {k: eta2(C_rm[:, j], rm_scene) for j, k in enumerate(SAC)},
	             'realman_position': {k: eta2(C_rm[:, j], rm_pos) for j, k in enumerate(SAC)},
	             'sim_room': {k: eta2(C_sim[:, j], room) for j, k in enumerate(SAC)},
	             'sim_proxy_t60x_vol': {k: eta2(C_sim[:, j], proxy) for j, k in enumerate(SAC)}}
	R['cue_stats_used'] = {'realman_recomputed': st_rm, 'sim_ipd16_sac': {k: st_sim[k] for k in SAC}}
	R['targets'] = {'realman': target_shares(C_rm, st_rm, {'same_scene': rm_scene, 'same_scene_same_position': rm_pos}, np.random.default_rng(seed)),
	                'sim': target_shares(C_sim, st_sim, {'same_room': room, 'same_proxy_cell': proxy}, np.random.default_rng(seed))}
	# ---------------- rules
	r_rm, r_sim = R['reliability']['realman']['tdoa']['r2_lin'], R['reliability']['sim']['tdoa']['r2_lin']
	ts = R['targets']['realman']['same_scene']
	R['rules'] = dict(cue_unusable=bool(r_rm < 0.5 * r_sim), cue_ratio=r_rm / r_sim,
	                  scene_dominated=bool(ts['mass_share'] >= 0.5 and ts['ratio'] >= 3), same_scene_mass=ts['mass_share'], same_scene_ratio=ts['ratio'])
	R['n'], R['seed'], R['seconds'] = N, seed, time.time() - t0
	json.dump(R, open(out, 'w'), indent=1)
	print(json.dumps(R, indent=1), flush=True)


if __name__ == '__main__':
	main(*sys.argv[1:9])
