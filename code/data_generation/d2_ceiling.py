"""
    Phase 0 D2 (Yotam 11-28, data only, no model): how much of the swap target x(s, r) is determined by (dry s, RIR r),
    and how much is per-clip noise? Extends check 3 (room_share.py), which could not separate the noise from the
    source x room interaction.

    Re-rendering. Every clip of paired v2 is rebuilt exactly as gen_simu_paired.Renderer.render: the dry source (the
    md5-checked dry tar of check 3; paired v2 has the same seed and utterances as v1, checked here for every utterance) *
    the stored two-channel RIR and direct-path RIR (<tar>.rirs.npz, x peak), then diffuse white noise at the clip's
    stored SNR (re the direct path), peak-normalised. Two noise draws per clip: 'a' = the original seed
    (seed + 2,000,000 + clip id; checked against the stored wav on the first clips), 'b' = an independent seed. Same
    source, RIR and SNR: only the noise waveform differs.

    Features (the swap loss's STFT and normalisation; ipd16 standardised with C v2's spatial input statistics):
      frame   per-frame ipd16 channels: log|L|, ILD, cos IPD, sin IPD (the current swap target; IPD weighted per bin
              by the loss's magnitude weight)
      seg16   per 16-frame segment (256 ms = one decoder patch column), from the segment-summed spectra:
              log sum|L|^2, ILD = log sum|R|^2 - log sum|L|^2, cos / sin of the cross-spectrum phase angle(sum L R*),
              IC = |sum L R*| / sqrt(sum|L|^2 sum|R|^2) (interaural coherence)
      clip    the same five over the whole clip (256 frames): one value per frequency bin per clip
    Variance (around each bin's mean over all clips, frames or segments; weighted as above) is split into
      noise        0.5 E[(f_a - f_b)^2]: what no model can predict, even knowing s and r exactly;
      room main    from scene groups (500 held-out scenes x their 4 utterances): total - within-scene x k/(k-1);
      speech main  from utterance groups (500 utterances x their 4 scenes): total - within-utterance x k/(k-1);
      interaction  the rest (total - room - speech - noise): source x room, needs both encoders.
    Ceiling = 1 - noise share: the explained variance a decoder that knew s and r exactly could reach.
    Bands: 0-2 / 2-4 / 4-6 / 6-8 kHz and all.

    Usage: python d2_ceiling.py --out <json> [--n_groups 500]
"""
import argparse
import io
import json
import os
import sys
import time

import numpy as np
import soundfile
import torch
from scipy.signal import fftconvolve

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import room_share as rs  # noqa: E402
from utils_noise import NoiseSignal  # noqa: E402

X = '/scratch200/yotams2/SAC-SAR-SSL'
TAR = f'{X}/data/MicSig/simu_paired_pretrain_v2.tar'
TAR_V1 = f'{X}/data/MicSig/simu_paired_pretrain.tar'
DRY = f'{X}/data/MicSig/simu_paired_dry.tar'
STATS = f'{X}/exp/joint_pretrain/pilotC_v2r/joint_final.pth'
FS, N = rs.FS, rs.NSAMPLE
FEATS = {'frame': ['logL', 'ILD', 'cosIPD', 'sinIPD'], 'seg16': ['logL', 'ILD', 'cosIPD', 'sinIPD', 'IC'],
		 'clip': ['logL', 'ILD', 'cosIPD', 'sinIPD', 'IC']}
BANDS = rs.BANDS + [(0, 256)]


class Dry:
	def __init__(self, tar):
		idx = json.load(open(tar + '.index.json'))
		self.tar, self.idx, self.fh = tar, idx, None

	def __call__(self, u):
		if self.fh is None:
			self.fh = open(self.tar, 'rb')
		off, size = self.idx[f'dry/{u}.wav']
		self.fh.seek(off)
		return soundfile.read(io.BytesIO(self.fh.read(size)), dtype='float64')[0]


class Acc:
	""" per (channel, bin): total weighted sums (draw a), within-group sum around the group mean (draw a), noise sum. """
	def __init__(self, C):
		z = lambda: np.zeros((C, 256))
		self.w, self.wx, self.wx2, self.within, self.wgrp, self.nse, self.wn = z(), z(), z(), z(), z(), z(), z()

	def add(self, Xa, Xb, Wa, Wb):
		""" (k, C, 256, T) values and weights of one group, both noise draws. """
		sw = Wa.sum(0)
		m = np.where(sw > 0, (Wa * Xa).sum(0) / np.maximum(sw, 1e-12), 0.0)
		self.within += (Wa * (Xa - m) ** 2).sum(axis=(0, 3)); self.wgrp += Wa.sum(axis=(0, 3))
		self.w += Wa.sum(axis=(0, 3)); self.wx += (Wa * Xa).sum(axis=(0, 3)); self.wx2 += (Wa * Xa ** 2).sum(axis=(0, 3))
		Wn = np.sqrt(Wa * Wb)
		self.nse += (Wn * (Xa - Xb) ** 2).sum(axis=(0, 3)); self.wn += Wn.sum(axis=(0, 3))

	def bands(self, k):
		tot_f = self.wx2 - self.wx ** 2 / np.maximum(self.w, 1e-12)
		out = []
		for lo, hi in BANDS:
			V = tot_f[:, lo:hi].sum(1) / self.w[:, lo:hi].sum(1)
			Wi = self.within[:, lo:hi].sum(1) / self.wgrp[:, lo:hi].sum(1) * k / (k - 1)
			Nv = 0.5 * self.nse[:, lo:hi].sum(1) / self.wn[:, lo:hi].sum(1)
			out.append((V, Wi, Nv))
		return out  # per band: (C,) total, corrected within-group, noise variance


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--out', required=True)
	ap.add_argument('--n_groups', type=int, default=500)
	ap.add_argument('--n_check', type=int, default=8)
	a = ap.parse_args()
	torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
	t0 = time.time()
	log = lambda s: print(f'[d2 {time.time() - t0:5.0f}s] {s}', flush=True)
	m = np.load(TAR + '.meta.npz', allow_pickle=True)
	m1 = np.load(TAR_V1 + '.meta.npz', allow_pickle=True)
	k, n_scenes, seed = int(m['k']), int(m['n_scenes']), int(m['seed'])
	md5 = {int(u): h for u, h in zip(m['utt'], m['src_md5'])}
	md5_1 = {int(u): h for u, h in zip(m1['utt'], m1['src_md5'])}
	assert int(m1['seed']) == seed and all(md5[u] == md5_1[u] for u in md5), 'paired v2 utterances differ from v1 (dry tar)'
	log(f'paired v2: {n_scenes} scenes x {k}; all {len(md5)} utterance md5s equal v1 (the dry tar\'s source)')
	R = np.load(TAR + '.rirs.npz')
	rir, rir_dp, peak = R['rir'], R['rir_dp'], R['peak']
	assert (R['scene'] == np.arange(n_scenes)).all()
	dry = Dry(DRY)
	noise = NoiseSignal(T=N / FS, fs=FS, nmic=2, noise_type='diffuse_white', noise_path='', c=343.0)
	st = torch.load(STATS, map_location='cpu', weights_only=False)['model']
	in_mean, in_std = st['streams.spat.in_mean'].float(), st['streams.spat.in_std'].float()
	stft_mod = rs.at_module.STFT(win_len=rs.WIN_LEN, win_shift_ratio=rs.WIN_SHIFT_RATIO, nfft=rs.NFFT)

	def render(cid, draw):
		r, u = int(m['scene'][cid]), int(m['utt'][cid])
		src = dry(u)
		h = rir[r].astype(np.float64).T * peak[r]
		hd = rir_dp[r].astype(np.float64).T * peak[r]
		clean = fftconvolve(src[:, None], h, axes=0)[:N]
		dp = fftconvolve(src[:, None], hd, axes=0)[:N]
		np.random.seed(seed + 2_000_000 + cid if draw == 'a' else seed + 9_000_000 + cid)
		noi = noise.generate_random_noise(mic_pos=np.asarray(m['mic_pos'][cid], dtype=np.float64))
		sig = noise.add_noise(clean, noi, float(m['snr'][cid]), mic_sig_dp=dp)
		return sig / max(np.abs(sig).max(), np.abs(dp).max()) * 0.9

	# reproduction check against the stored clips
	stored = rs.TarClips(TAR)
	cs = []
	for cid in range(a.n_check):
		x, y = render(cid, 'a'), stored[cid].astype(np.float64)
		cs.append(10 * np.log10(((x - y) ** 2).sum() / (y ** 2).sum()))
	log(f'reproduction of the stored wav (draw a), error re signal power, dB: {np.round(cs, 1).tolist()}')

	@torch.no_grad()
	def feats(sigs):
		S = rs.shared_stft(stft_mod, torch.as_tensor(np.stack(sigs)).float())  # (n, 2, 257, nt)
		out = {}
		Xf = ((rs.ipd16_raw(S) - in_mean) / in_std).double()
		mag = rs.fit_frames((S[:, :, rs.FRE_RANGE].abs().prod(dim=1)).sqrt()[:, None])
		wi = (mag / mag.mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8)).clamp(max=5.0).double()
		one = torch.ones_like(wi)
		out['frame'] = (Xf.numpy(), torch.cat([one, one, wi, wi], 1).numpy())
		L = rs.fit_frames(S[:, 0, rs.FRE_RANGE].to(torch.complex128))
		Rr = rs.fit_frames(S[:, 1, rs.FRE_RANGE].to(torch.complex128))
		for name, seg in (('seg16', 16), ('clip', 256)):
			sh = (L.shape[0], 256, 256 // seg, seg)
			pL = (L.abs() ** 2).reshape(sh).sum(-1); pR = (Rr.abs() ** 2).reshape(sh).sum(-1)
			cr = (L * Rr.conj()).reshape(sh).sum(-1)
			eps = 1e-8
			F_ = torch.stack([torch.log(pL + eps), torch.log(pR + eps) - torch.log(pL + eps), torch.cos(cr.angle()),
							  torch.sin(cr.angle()), cr.abs() / torch.sqrt(pL * pR + eps)], 1).double()
			out[name] = (F_.numpy(), np.ones(F_.shape))
		return out

	rng = np.random.RandomState(0)
	groups = {'scene': [list(range(r * k, r * k + k)) for r in range(n_scenes - args_val(n_scenes), n_scenes)][:a.n_groups],
			  'utt': [list(np.flatnonzero(m['utt'] == u)) for u in rng.choice(n_scenes, a.n_groups, replace=False)]}
	acc = {g: {f: Acc(len(c)) for f, c in FEATS.items()} for g in groups}
	for g, gl in groups.items():
		for gi, cids in enumerate(gl):
			fa, fb = feats([render(c, 'a') for c in cids]), feats([render(c, 'b') for c in cids])
			for f in FEATS:
				acc[g][f].add(fa[f][0], fb[f][0], fa[f][1], fb[f][1])
			if gi % 100 == 0:
				log(f'{g} groups {gi}/{len(gl)}')
	res = {'protocol': __doc__, 'reproduction_error_db': cs, 'n_groups': a.n_groups, 'k': k, 'bands': rs.BAND_NAMES, 'features': {}}
	for f, chans in FEATS.items():
		bs, bu = acc['scene'][f].bands(k), acc['utt'][f].bands(k)
		r = {}
		for ci, c in enumerate(chans):
			rows = []
			for (Vs, Ws, Ns), (Vu, Wu, Nu) in zip(bs, bu):
				noise_sh = 0.5 * (Ns[ci] / Vs[ci] + Nu[ci] / Vu[ci])
				room = 1 - Ws[ci] / Vs[ci]
				speech = 1 - Wu[ci] / Vu[ci]
				rows.append({'noise': float(noise_sh), 'room_main': float(room), 'speech_main': float(speech),
							 'interaction': float(1 - noise_sh - room - speech), 'ceiling': float(1 - noise_sh),
							 'total_var_scene_groups': float(Vs[ci]), 'total_var_utt_groups': float(Vu[ci])})
			r[c] = rows
		res['features'][f] = r
	os.makedirs(os.path.dirname(a.out), exist_ok=True)
	json.dump(res, open(a.out, 'w'), indent=1)
	print('\n| feature | channel | ceiling | noise | room main | speech main | interaction | room main per band (0-2/2-4/4-6/6-8 kHz) |')
	print('|---|---|---|---|---|---|---|---|')
	for f, r in res['features'].items():
		for c, rows in r.items():
			x = rows[-1]
			print(f"| {f} | {c} | {x['ceiling']:.2f} | {x['noise']:.2f} | {x['room_main']:.2f} | {x['speech_main']:.2f} | "
				  f"{x['interaction']:.2f} | " + ' / '.join(f"{y['room_main']:.2f}" for y in rows[:4]) + ' |')
	log(f'-> {a.out}')


def args_val(n_scenes):
	return 500  # the held-out scenes of every paired-v2 run ([12000, 12500))


if __name__ == '__main__':
	main()
