"""
    P2 amendment check (Yotam 11-28, data only, no model): which clip-resolution target is most room-determined?
    D2's protocol (d2_ceiling.py: every clip re-rendered from its dry source + stored RIR at its SNR, two independent noise
    draws; 500 scene groups = held-out scenes x 4 utterances, 500 utterance groups x 4 scenes; variance split into
    noise / room main / speech main / interaction, group shares x k/(k-1)), on the 16 bands of the P2 head (16 bins each).
    Variants (per clip, per band b):
      V4  = cos / sin of angle(C_f), IC_f, each per bin (C_f = mean_t X_L X_R*, IC_f = |C_f| / sqrt(P_L,f P_R,f)) then
            averaged over the band's bins; + clip ILD_b (band mean of the time-mean of the standardised ILD channel)
            [= the P2 code as implemented]
      V2  = Re, Im of gamma_b = C_b / sqrt(P_L,b P_R,b), C_b = mean over t and f in b of X_L X_R*, P = mean |X|^2
      V3  = V2 + clip ILD_b
      V2pb (extra diagnostic) = Re, Im of the per-bin gamma_f, averaged over the band (no cross-bin phase cancellation)
    IC terciles: each (group, band) cell is assigned by its group-mean IC_b (V4's IC) against the terciles of all clip x
    band IC values; shares are recomputed within each tercile (cells keep their whole group).
    'room' = room main share; reported per component and band, averaged over bands, and per tercile.
    Usage: python d2b_coherence.py --out <json> [--n_groups 500]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import d2_ceiling as d2  # noqa: E402
import room_share as rs  # noqa: E402

COMP = {'V4': ['cosIPD', 'sinIPD', 'IC', 'ILD'], 'V2': ['Re', 'Im'], 'V2pb': ['Re', 'Im']}  # V3 = V2 + V4's ILD
NB = 16


class Acc:
	""" per (component, band) and per tercile (0, 1, 2; 3 = all): sums for total, within-group, noise. """
	def __init__(self, C):
		z = lambda: np.zeros((4, C, NB))
		self.n, self.x, self.x2, self.within, self.ng, self.nse = z(), z(), z(), z(), z(), z()

	def add(self, Xa, Xb, terc):
		""" Xa, Xb (k, C, NB); terc (NB,) tercile of each band cell. """
		m = Xa.mean(0)
		for t in (None,) + tuple(range(3)):
			sel = np.ones(NB, bool) if t is None else terc == t
			i = 3 if t is None else t
			s = lambda v: v[..., sel] if v.ndim == 2 else v[:, :, sel]
			self.n[i][:, sel] += Xa.shape[0]; self.x[i][:, sel] += Xa.sum(0)[:, sel]; self.x2[i][:, sel] += (Xa ** 2).sum(0)[:, sel]
			self.within[i][:, sel] += ((Xa - m) ** 2).sum(0)[:, sel]; self.ng[i][:, sel] += Xa.shape[0]
			self.nse[i][:, sel] += ((Xa - Xb) ** 2).sum(0)[:, sel]

	def shares(self, k):
		""" -> total var, corrected within-group var, noise var: (4 terciles, C, NB) """
		n = np.maximum(self.n, 1)
		V = self.x2 / n - (self.x / n) ** 2
		return V, self.within / np.maximum(self.ng, 1) * k / (k - 1), 0.5 * self.nse / n


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--out', required=True)
	ap.add_argument('--n_groups', type=int, default=500)
	a = ap.parse_args()
	torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
	t0 = time.time()
	log = lambda s: print(f'[d2b {time.time() - t0:5.0f}s] {s}', flush=True)
	m = np.load(d2.TAR + '.meta.npz', allow_pickle=True)
	k, n_scenes, seed = int(m['k']), int(m['n_scenes']), int(m['seed'])
	R = np.load(d2.TAR + '.rirs.npz')
	rir, rir_dp, peak = R['rir'], R['rir_dp'], R['peak']
	dry = d2.Dry(d2.DRY)
	noise = d2.NoiseSignal(T=d2.N / d2.FS, fs=d2.FS, nmic=2, noise_type='diffuse_white', noise_path='', c=343.0)
	st = torch.load(d2.STATS, map_location='cpu', weights_only=False)['model']
	in_mean, in_std = st['streams.spat.in_mean'].float(), st['streams.spat.in_std'].float()
	stft_mod = rs.at_module.STFT(win_len=rs.WIN_LEN, win_shift_ratio=rs.WIN_SHIFT_RATIO, nfft=rs.NFFT)

	def render(cid, draw):  # as d2_ceiling.render
		r, u = int(m['scene'][cid]), int(m['utt'][cid])
		src = dry(u)
		h = rir[r].astype(np.float64).T * peak[r]; hd = rir_dp[r].astype(np.float64).T * peak[r]
		clean = d2.fftconvolve(src[:, None], h, axes=0)[:d2.N]; dp = d2.fftconvolve(src[:, None], hd, axes=0)[:d2.N]
		np.random.seed(seed + 2_000_000 + cid if draw == 'a' else seed + 9_000_000 + cid)
		noi = noise.generate_random_noise(mic_pos=np.asarray(m['mic_pos'][cid], dtype=np.float64))
		sig = noise.add_noise(clean, noi, float(m['snr'][cid]), mic_sig_dp=dp)
		return sig / max(np.abs(sig).max(), np.abs(dp).max()) * 0.9

	@torch.no_grad()
	def feats(sigs):
		S = rs.shared_stft(stft_mod, torch.as_tensor(np.stack(sigs)).float())
		tgt = (rs.ipd16_raw(S) - in_mean) / in_std
		L = rs.fit_frames(S[:, 0, rs.FRE_RANGE]).to(torch.complex128)
		Rr = rs.fit_frames(S[:, 1, rs.FRE_RANGE]).to(torch.complex128)
		n = L.shape[0]
		band = lambda x: x.reshape(n, NB, -1).mean(-1)
		cf = (L * Rr.conj()).mean(-1)  # (n, 256) per-bin clip cross-spectrum
		pLf, pRf = (L.abs() ** 2).mean(-1), (Rr.abs() ** 2).mean(-1)
		gf = cf / torch.sqrt(pLf * pRf + 1e-12)
		ang = torch.angle(cf)
		ild = band(tgt[:, 1].double().mean(-1))
		Cb, pLb, pRb = band(cf), band(pLf), band(pRf)  # mean over t and f in b
		gb = Cb / torch.sqrt(pLb * pRb + 1e-12)
		out = {'V4': torch.stack([band(torch.cos(ang)), band(torch.sin(ang)), band(gf.abs()), ild], 1),
			   'V2': torch.stack([gb.real, gb.imag], 1), 'V2pb': torch.stack([band(gf.real), band(gf.imag)], 1)}
		return {v: x.numpy() for v, x in out.items()}  # (n, C, NB)

	rng = np.random.RandomState(0)
	groups = {'scene': [list(range(r * k, r * k + k)) for r in range(n_scenes - 500, n_scenes)][:a.n_groups],
			  'utt': [list(np.flatnonzero(m['utt'] == u)) for u in rng.choice(n_scenes, a.n_groups, replace=False)]}
	F = {g: [] for g in groups}
	for g, gl in groups.items():
		for gi, cids in enumerate(gl):
			F[g].append((feats([render(c, 'a') for c in cids]), feats([render(c, 'b') for c in cids])))
			if gi % 100 == 0:
				log(f'{g} groups {gi}/{len(gl)}')
	ic_all = np.concatenate([fa['V4'][:, 2] for g in F for fa, _ in F[g]])  # (clips, NB)
	q = np.quantile(ic_all, [1 / 3, 2 / 3])
	log(f'IC terciles (all clip x band values): {q.round(3).tolist()}')
	acc = {g: {v: Acc(len(c)) for v, c in COMP.items()} for g in groups}
	for g in groups:
		for fa, fb in F[g]:
			terc = np.digitize(fa['V4'][:, 2].mean(0), q)  # (NB,) cell tercile from the group-mean IC
			for v in COMP:
				acc[g][v].add(fa[v], fb[v], terc)
	res = {'protocol': __doc__, 'ic_terciles': q.tolist(), 'n_groups': a.n_groups, 'variants': {}}
	for v, comps in COMP.items():
		Vs, Ws, Ns = acc['scene'][v].shares(k)
		Vu, Wu, Nu = acc['utt'][v].shares(k)
		with np.errstate(invalid='ignore', divide='ignore'):
			noise_sh = 0.5 * (Ns / Vs + Nu / Vu); room = 1 - Ws / Vs; speech = 1 - Wu / Vu
		inter = 1 - noise_sh - room - speech
		r = {}
		for ci, c in enumerate(comps):
			r[c] = {t: {'room': room[ti, ci].tolist(), 'noise': noise_sh[ti, ci].tolist(), 'interaction': inter[ti, ci].tolist(),
						'speech': speech[ti, ci].tolist(), 'room_mean': float(np.nanmean(room[ti, ci])),
						'noise_mean': float(np.nanmean(noise_sh[ti, ci])), 'interaction_mean': float(np.nanmean(inter[ti, ci])),
						'n_cells_scene_groups': int((acc['scene'][v].ng[ti, ci] > 0).sum())}
					for ti, t in enumerate(['low', 'mid', 'high', 'all'])}
		res['variants'][v] = r
	V4, V2 = res['variants']['V4'], res['variants']['V2']
	mean_over = lambda var, comps, t: float(np.mean([var[c][t]['room_mean'] for c in comps]))
	summ = {t: {'V4': mean_over(V4, COMP['V4'], t), 'V4_no_ILD': mean_over(V4, ['cosIPD', 'sinIPD', 'IC'], t),
				'V2': mean_over(V2, COMP['V2'], t), 'V3': float(np.mean([V2['Re'][t]['room_mean'], V2['Im'][t]['room_mean'], V4['ILD'][t]['room_mean']])),
				'V2pb': mean_over(res['variants']['V2pb'], COMP['V2pb'], t), 'ILD': V4['ILD'][t]['room_mean']}
			for t in ['low', 'mid', 'high', 'all']}
	res['summary_room_mean_over_bands_and_components'] = summ
	use_v2 = summ['all']['V2'] >= summ['all']['V4'] - 0.02 and summ['low']['V2'] >= summ['low']['V4']
	add_ild = summ['all']['ILD'] >= 0.5
	res['decision'] = {'use_V2': bool(use_v2), 'add_ILD': bool(add_ild),
					   'choice': ('V3' if add_ild else 'V2') if use_v2 else 'V4'}
	json.dump(res, open(a.out, 'w'), indent=1)
	print('\n| variant / component | room (all) | noise | interaction | room low IC | mid | high |')
	print('|---|---|---|---|---|---|---|')
	for v, comps in COMP.items():
		for c in comps:
			x = res['variants'][v][c]
			print(f"| {v} {c} | {x['all']['room_mean']:.3f} | {x['all']['noise_mean']:.3f} | {x['all']['interaction_mean']:.3f} | "
				  f"{x['low']['room_mean']:.3f} | {x['mid']['room_mean']:.3f} | {x['high']['room_mean']:.3f} |")
	print('\nroom main share, mean over bands and components: ' + json.dumps(summ))
	print('per band, room (all): ' + '; '.join(f"{v} {c} " + '/'.join(f'{y:.2f}' for y in res['variants'][v][c]['all']['room'])
											  for v, comps in COMP.items() for c in comps))
	print(f"decision: {res['decision']}")
	log(f'-> {a.out}')


if __name__ == '__main__':
	main()
