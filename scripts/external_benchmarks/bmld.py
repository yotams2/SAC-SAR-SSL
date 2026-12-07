""" BMLD benchmark (arXiv 2606.14820, Chen/Yu/He 2026), re-implemented from the paper (no code released).
	Yotam 2026-12-07 14:55; protocol + predictions pre-registered in results/decisions.md before any model was run.

	Stimuli (generated here, nothing stored): fs 16 kHz, duration 4.112 s (= our pretraining window; the paper gives none),
	per trial one diotic Gaussian white-noise masker (broadband, RMS 1) shared BIT-EXACT by the three conditions
	N0, S0N0 (tone +s both ears), SpiN0 (tone +s left, -s right). Tone: f in {125, 250, 500, 1000, 2000, 4000} Hz, random
	phase per trial, 10 ms raised-cosine ramps, SNR = tone power / broadband noise power (paper does not define it).
	Each channel then scaled to unit variance (paper 2.1), then each model's own front end.
	Metric (paper Eq. 1): BMLD = 20 log10(||Z(SpiN0) - Z(N0)|| / ||Z(S0N0) - Z(N0)||), Z = final-layer embedding,
	global average pooling over time. Per cell: mean over trials, bootstrap 95 % CI (2,000), sign-flip permutation p
	(5,000), BH-FDR q 0.05 across the cells of a model.
	Models: ipd16 {nosac, sac, nosac_2x, sac_2x} (+ random-init ipd16: context, the input already holds cos/sin IPD),
	readout = pretrain_probe._ipd16_batch 'sc2' pooling (mean over all real patches, 768-d);
	GRAM-T binaural-frame (our reference) and binaural-time (likely the paper's model; sanity check),
	readout = pretrain_probe._gramt_batch whole clip (mean over real time tokens, 6,144-d).
	Out: <OUT>/bmld_trials_<model>.npz (per-trial BMLD) ; stats in bmld_stats.py.
	usage: bmld.py --model ipd16_sac [--n 100] [--smoke]
"""
import argparse, os, sys, time
import numpy as np, torch

sys.path.insert(0, os.path.expanduser('~/sac-ssamba/src')); sys.path.insert(0, os.path.expanduser('~/sac-ssamba/src/binaural_dual_stream_sac'))
sys.path.insert(0, os.path.expanduser('~/SAC-SAR-SSL/code'))
import pretrain_probe as pp

FS, DUR = 16000, 65792  # 4.112 s
FREQS = [125, 250, 500, 1000, 2000, 4000]
SNRS = [-30, -25, -20, -14, -10, -4, 0]  # paper table: -14 / -4 / 0; Fig. 1b reaches < -20
OUT = '/scratch200/yotams2/SAC-SAR-SSL/exp/external_benchmarks/bmld'
ENC = '/scratch200/yotams2/SAC-SAR-SSL/exp/ssamba_pretrain'
SEED_BASE = 30_000_000  # fresh range (seed rule: above every range used so far)


def stimuli(f, snr, trial):
	rng = np.random.default_rng(SEED_BASE + 100_000 * FREQS.index(f) + 1_000 * SNRS.index(snr) + trial)
	n = rng.standard_normal(DUR)
	n /= n.std()
	t = np.arange(DUR) / FS
	s = np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
	r = int(0.01 * FS); ramp = 0.5 * (1 - np.cos(np.pi * np.arange(r) / r))
	s[:r] *= ramp; s[-r:] *= ramp[::-1]
	s *= np.sqrt(10 ** (snr / 10)) / s.std()
	conds = {'N0': (n, n), 'S0N0': (n + s, n + s), 'SpiN0': (n + s, n - s)}
	out = {}
	for k, (l, rr) in conds.items():
		w = np.stack([l / l.std(), rr / rr.std()]).astype(np.float32)  # per-channel unit variance (paper 2.1)
		out[k] = torch.from_numpy(w)
	return out


def build(model, dev):
	probe = pp.PretrainProbe.__new__(pp.PretrainProbe); probe.device = dev
	if model == 'pinnanet':  # context row (Yotam 12-07 16:25): own ITD extractor, same pooling as GRAM-T
		from gramt_wrapper import PinnaNetEncoder
		enc = PinnaNetEncoder('labhamlet/PinnaNet').to(dev).eval()
		return lambda ws: probe._gramt_batch(enc, ws, 'spatial')
	if model.startswith('gramt'):
		from gramt_wrapper.gramt_encoder import GRAMTEncoder
		enc = GRAMTEncoder(model_id={'gramt_bf': 'labhamlet/gramt-binaural-frame', 'gramt_bt': 'labhamlet/gramt-binaural-time'}[model]).to(dev).eval()
		return lambda ws: probe._gramt_batch(enc, ws, 'spatial')
	import common.utils_module as at_module
	probe._ipd16_stft = at_module.STFT(win_len=512, win_shift_ratio=0.5, nfft=512).to(dev)
	if model == 'ipd16_random':
		ds = pp.load_ipd16_model('random', dev, template_ckpt=f'{ENC}/ipd16_nosac/encoder_final.pth')
	else:
		ds = pp.load_ipd16_model(f'{ENC}/{model}/encoder_final.pth', dev)
	ds.eval()
	return lambda ws: probe._ipd16_batch(ds, ws, 'sc2')


def main():
	ap = argparse.ArgumentParser(); ap.add_argument('--model', required=True); ap.add_argument('--n', type=int, default=100)
	ap.add_argument('--smoke', action='store_true'); a = ap.parse_args()
	dev = 'cuda' if torch.cuda.is_available() else 'cpu'
	os.makedirs(OUT, exist_ok=True)
	freqs, snrs, n = (([500], [-14, 0], 4) if a.smoke else (FREQS, SNRS, a.n))
	emb = build(a.model, dev)
	B = np.full((len(freqs), len(snrs), n), np.nan); D0 = np.full_like(B, np.nan); Dpi = np.full_like(B, np.nan)
	t0 = time.time()
	with torch.no_grad():
		for i, f in enumerate(freqs):
			for j, snr in enumerate(snrs):
				for k0 in range(0, n, 16):
					trials = list(range(k0, min(n, k0 + 16)))
					st = [stimuli(f, snr, k) for k in trials]
					ws = [x[c] for x in st for c in ('N0', 'S0N0', 'SpiN0')]
					Z = emb(ws).double().cpu().numpy().reshape(len(trials), 3, -1)
					assert np.isfinite(Z).all()
					d0 = np.linalg.norm(Z[:, 1] - Z[:, 0], axis=1); dpi = np.linalg.norm(Z[:, 2] - Z[:, 0], axis=1)
					D0[i, j, trials], Dpi[i, j, trials] = d0, dpi
					B[i, j, trials] = 20 * np.log10(dpi / np.maximum(d0, 1e-12))
				print(f'  {a.model} f {f} snr {snr}: BMLD {np.nanmean(B[i, j]):+.2f} dB ({time.time() - t0:.0f}s)', flush=True)
	np.savez(f'{OUT}/bmld_trials_{a.model}' + ('_smoke' if a.smoke else '') + '.npz', bmld=B, d_s0=D0, d_spi=Dpi,
			 freqs=freqs, snrs=snrs, dur=DUR, fs=FS, seed_base=SEED_BASE)
	print(f'[saved] {a.model} {B.shape} in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
	main()
