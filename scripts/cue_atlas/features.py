""" Cue atlas (Yotam 2026-12-02 23:20), §1: hand-crafted clip-level features from a noisy reverberant binaural clip
	(unprivileged: the signal only; the one fixed hardware constant used is the nominal mic spacing, for the CDR's
	diffuse-coherence model). numpy / scipy / parselmouth / opensmile; the torch-based training cues (SAC-5, eGeMAPS-18)
	are computed in extract.py with the training code.

	clip_features(sig (n, 2) float, fs=16000, mic_dist=...) -> {name: float}; FAMILY[name] -> family.
	Families: spatial-interaural, room, speaker-paralinguistic, content-ish, level-noise.
	Parameters (documented in results/analysis/cue_atlas/README.md):
	  STFT 512-pt Hann, hop 256 (32 / 16 ms); 8 log-spaced bands 100-8000 Hz (interaural, LTAS: 16 bands).
	  GCC-PHAT: clip-averaged PHAT cross-spectrum, integer lags -16..16 (+-1 ms), peak lag by parabolic interpolation.
	  IPD: energy-weighted (|L||R|) circular mean (cos, sin) and circular variance 1 - |R| per band.
	  MSC: |sum_t L R*|^2 / (sum |L|^2 sum |R|^2) per bin, band mean.  IACC: 80-ms frames (hop 40 ms) within 20 dB of the
	  loudest frame, max |normalised cross-correlation| over +-1 ms, mean.
	  CDR: Schwarz & Kellermann 2015 DOA-independent unbiased estimator (their estimate_cdr_nodoa), recursive coherence
	  smoothing lambda 0.68, diffuse coherence sinc(2 pi f d / c), d = nominal mic spacing; per band (250-500, 500-1k,
	  1-2k, 2-4k Hz) median over frames, in dB (CDR floored at 1e-3).
	  Free-decay analysis (octave bands 250..4k, 4th-order Butterworth): 10-ms frame energy (dB), 3-frame smoothed;
	  free decays = runs of >= 8 frames (80 ms) strictly falling, total drop >= 10 dB; slope by least squares (dB/s);
	  per band median slope; decay_t60 = -60 / median slope over the 500 / 1k / 2k bands (Schroeder-style, on free decays).
	  Early / late proxy: over broadband free decays, energy of the first 50 ms vs the next 50-200 ms (dB), median.
	  Tail flatness: spectral flatness (geometric / arithmetic mean power, 100-8000 Hz) of STFT frames inside free decays.
	  Modulation spectrum (mid): 4 bands (250-500 ... 2-4k), Hilbert envelope at 200 Hz, fraction of modulation energy in
	  0.5-4 / 4-16 / 16-64 Hz, band-averaged.
	  eGeMAPS-88: opensmile eGeMAPSv02 Functionals on the mid channel. MFCC: 25-ms Hann / 10-ms hop, 40 HTK mels, log,
	  DCT-II ortho, 13 coefficients, mean + std. LTAS: 16 log-spaced bands 100-8000 Hz, dB relative to the clip's total.
	  Praat (parselmouth, defaults): voiced-frame fraction of To Pitch (ac, 75-600 Hz).
	  Level / noise: RMS (dBFS, mid); frame-energy dynamic range (95th - 5th percentile of 25-ms frame dB); WADA-SNR
	  (Kim & Stern 2008: G = log mean|z| - mean log|z| mapped to SNR via a gamma(0.4) speech + Gaussian noise table,
	  simulated once, seeded).
	  NOT included: SRMR (no installable standard implementation here; asked Yotam); a blind T60 standard implementation
	  (none available; decay_t60 above is the free-decay estimate).
"""
import math
import os
import sys

import numpy as np
import scipy.signal as ss

FS = 16000
NFFT, HOP = 512, 256
C = 343.0
B8 = np.geomspace(100, 8000, 9)
B16 = np.geomspace(100, 8000, 17)
CDR_BANDS = [(250, 500), (500, 1000), (1000, 2000), (2000, 4000)]
OCT = [250, 500, 1000, 2000, 4000]
_smile = None


def _stft(x):
	_, _, Z = ss.stft(x, FS, window='hann', nperseg=NFFT, noverlap=NFFT - HOP, boundary=None, padded=False)
	return Z  # (257, T)


FREQS = np.fft.rfftfreq(NFFT, 1 / FS)


def _bands(edges):
	return [(FREQS >= lo) & (FREQS < hi) for lo, hi in zip(edges[:-1], edges[1:])]


def interaural(L, R, Zl, Zr):
	f = {}
	cross = Zl * np.conj(Zr)
	pl, pr = np.abs(Zl) ** 2, np.abs(Zr) ** 2
	# GCC-PHAT
	G = (cross / (np.abs(cross) + 1e-12)).mean(1)
	cc = np.fft.irfft(G, n=NFFT)
	lags = np.arange(-16, 17)
	curve = cc[lags % NFFT]
	k = int(np.argmax(curve))
	if 0 < k < len(curve) - 1:
		a, b, c = curve[k - 1], curve[k], curve[k + 1]
		d = 0.5 * (a - c) / (a - 2 * b + c + 1e-12)
	else:
		d = 0.0
	f['gcc_lag'] = (lags[k] + d) / FS
	f['gcc_peak'] = float(curve[k])
	for i, l in enumerate(lags):
		f[f'gcc_curve_{l:+03d}'] = float(curve[i])
	w = np.abs(Zl) * np.abs(Zr)
	for b, m in enumerate(_bands(B8)):
		f[f'ild_b{b}'] = 10 * np.log10((pl[m].sum() + 1e-12) / (pr[m].sum() + 1e-12))
		ph = np.angle(cross[m]); ww = w[m]
		Rv = (ww * np.exp(1j * ph)).sum() / (ww.sum() + 1e-12)
		th = np.angle(Rv)
		f[f'ipd_cos_b{b}'], f[f'ipd_sin_b{b}'], f[f'ipd_cvar_b{b}'] = math.cos(th), math.sin(th), 1 - abs(Rv)
		msc = np.abs(cross[m].sum(1)) ** 2 / (pl[m].sum(1) * pr[m].sum(1) + 1e-12)
		f[f'msc_b{b}'] = float(msc.mean())
	# early-window IACC (80-ms frames)
	n, hop = 1280, 640
	fr = [(L[i:i + n], R[i:i + n]) for i in range(0, len(L) - n + 1, hop)]
	e = np.array([10 * np.log10((a ** 2).sum() + (b ** 2).sum() + 1e-12) for a, b in fr])
	vals = []
	for (a, b), ei in zip(fr, e):
		if ei < e.max() - 20:
			continue
		xc = ss.correlate(a, b, mode='full', method='fft')[n - 1 - 16:n + 16]
		vals.append(np.abs(xc).max() / (math.sqrt((a ** 2).sum() * (b ** 2).sum()) + 1e-12))
	f['iacc_80ms'] = float(np.mean(vals)) if vals else np.nan
	return f


def cdr(Zl, Zr, mic_dist):
	lam = 0.68
	T = Zl.shape[1]
	Pll = np.zeros(Zl.shape[0]); Prr = np.zeros_like(Pll); Plr = np.zeros(Zl.shape[0], complex)
	out = np.zeros(Zl.shape)
	Gn = np.sinc(2 * FREQS * mic_dist / C)  # np.sinc(x) = sin(pi x) / (pi x)
	for t in range(T):
		Pll = lam * Pll + (1 - lam) * np.abs(Zl[:, t]) ** 2
		Prr = lam * Prr + (1 - lam) * np.abs(Zr[:, t]) ** 2
		Plr = lam * Plr + (1 - lam) * Zl[:, t] * np.conj(Zr[:, t])
		Gx = Plr / np.sqrt(Pll * Prr + 1e-20)
		Gx = np.where(np.abs(Gx) > 1, Gx / np.abs(Gx), Gx)
		re, a2 = Gx.real, np.abs(Gx) ** 2
		num = Gn * re - a2 - np.sqrt(np.maximum(Gn ** 2 * re ** 2 - Gn ** 2 * a2 + Gn ** 2 - 2 * Gn * re + a2, 0))
		out[:, t] = num / (a2 - 1 - 1e-12)
	out = np.maximum(out, 1e-3)
	f = {}
	for b, (lo, hi) in enumerate(CDR_BANDS):
		m = (FREQS >= lo) & (FREQS < hi)
		f[f'cdr_b{b}'] = float(10 * np.log10(np.median(out[m, 5:])))
	return f


def _frame_db(x, n=160):
	m = len(x) // n
	return 10 * np.log10((x[:m * n].reshape(m, n) ** 2).mean(1) + 1e-12)


def _free_decays(edb):
	""" runs of >= 8 strictly falling frames (3-frame smoothed), total drop >= 10 dB: list of (start, end) frame idx """
	s = np.convolve(edb, np.ones(3) / 3, mode='same')
	out, i = [], 1
	while i < len(s):
		if s[i] < s[i - 1]:
			j = i
			while j < len(s) and s[j] < s[j - 1]:
				j += 1
			if j - (i - 1) >= 8 and s[i - 1] - s[j - 1] >= 10:
				out.append((i - 1, j - 1))
			i = j
		else:
			i += 1
	return out, s


def room(mid, Zm):
	f = {}
	slopes_mid = []
	for fc in OCT:
		sos = ss.butter(4, [fc / math.sqrt(2), min(fc * math.sqrt(2), FS / 2 - 1)], btype='band', fs=FS, output='sos')
		edb = _frame_db(ss.sosfilt(sos, mid))
		segs, s = _free_decays(edb)
		sl = [np.polyfit(np.arange(a, b + 1) * 0.01, s[a:b + 1], 1)[0] for a, b in segs]
		f[f'decay_slope_{fc}'] = float(np.median(sl)) if sl else np.nan
		if fc in (500, 1000, 2000):
			slopes_mid += sl
	f['decay_t60'] = float(-60 / np.median(slopes_mid)) if slopes_mid and np.median(slopes_mid) < 0 else np.nan
	edb = _frame_db(mid)
	segs, s = _free_decays(edb)
	el = []
	lin = 10 ** (edb / 10)
	for a, b in segs:
		if a + 20 <= len(lin):
			el.append(10 * np.log10(lin[a:a + 5].sum() / (lin[a + 5:a + 20].sum() + 1e-12) + 1e-12))
	f['early_late_db'] = float(np.median(el)) if el else np.nan
	# tail flatness on STFT frames (16-ms hop) inside broadband free decays (10-ms frames)
	P = np.abs(Zm) ** 2
	band = (FREQS >= 100) & (FREQS <= 8000)
	fl = []
	for a, b in segs:
		for t in range(int(a * 160 / HOP), min(int(b * 160 / HOP) + 1, P.shape[1])):
			p = P[band, t] + 1e-12
			fl.append(np.exp(np.log(p).mean()) / p.mean())
	f['tail_flatness'] = float(np.mean(fl)) if fl else np.nan
	f['n_free_decays'] = float(len(segs))
	# modulation spectrum
	fr = np.zeros(3)
	for lo, hi in CDR_BANDS:
		sos = ss.butter(4, [lo, hi], btype='band', fs=FS, output='sos')
		env = np.abs(ss.hilbert(ss.sosfilt(sos, mid)))
		env = ss.resample_poly(env, 1, 80)  # 200 Hz
		env = env - env.mean()
		S = np.abs(np.fft.rfft(env * np.hanning(len(env)))) ** 2
		mf = np.fft.rfftfreq(len(env), 1 / 200)
		tot = S[(mf >= 0.5) & (mf < 64)].sum() + 1e-20
		fr += [S[(mf >= lo2) & (mf < hi2)].sum() / tot for lo2, hi2 in ((0.5, 4), (4, 16), (16, 64))]
	fr /= len(CDR_BANDS)
	f['mod_0.5_4'], f['mod_4_16'], f['mod_16_64'] = map(float, fr)
	return f


def _mel_fb(n_mels=40, nfft=512, fmin=0, fmax=8000):
	hz2mel = lambda h: 2595 * np.log10(1 + h / 700)
	mel2hz = lambda m: 700 * (10 ** (m / 2595) - 1)
	pts = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2))
	bins = np.fft.rfftfreq(nfft, 1 / FS)
	fb = np.zeros((n_mels, len(bins)))
	for i in range(n_mels):
		l, c, r = pts[i:i + 3]
		fb[i] = np.clip(np.minimum((bins - l) / (c - l), (r - bins) / (r - c)), 0, None)
	return fb


_FB = _mel_fb()


def spectral(mid):
	global _smile
	f = {}
	if _smile is None:
		sys.path.append('/scratch200/yotams2/venvs/atlas_pkgs')  # after the venv: opensmile only
		import opensmile
		_smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02, feature_level=opensmile.FeatureLevel.Functionals)
	df = _smile.process_signal(mid.astype(np.float32), FS)
	for k, v in df.iloc[0].items():
		f['egemaps88_' + k] = float(v)
	_, _, Z = ss.stft(mid, FS, window='hann', nperseg=400, noverlap=240, nfft=512, boundary=None, padded=False)
	mel = np.log(_FB @ (np.abs(Z) ** 2) + 1e-10)
	from scipy.fft import dct
	mf = dct(mel, type=2, axis=0, norm='ortho')[:13]
	for i in range(13):
		f[f'mfcc{i}_mean'], f[f'mfcc{i}_std'] = float(mf[i].mean()), float(mf[i].std())
	P = (np.abs(_stft(mid)) ** 2).mean(1)
	tot = 10 * np.log10(P[(FREQS >= 100) & (FREQS < 8000)].sum() + 1e-12)
	for b, m in enumerate(_bands(B16)):
		f[f'ltas_b{b:02d}'] = float(10 * np.log10(P[m].sum() + 1e-12) - tot)
	import parselmouth
	pitch = parselmouth.Sound(mid, FS).to_pitch()  # Praat defaults (ac, 75-600 Hz)
	f0 = pitch.selected_array['frequency']
	f['praat_voiced_frac'] = float((f0 > 0).mean())
	return f


def _wada_table(seed=0):
	rs = np.random.RandomState(seed)
	s = rs.gamma(0.4, 1.0, 200000) * rs.choice([-1, 1], 200000)
	s /= s.std()
	n = rs.randn(200000)
	snrs = np.arange(-20, 101)
	G = []
	for d in snrs:
		z = s + n * 10 ** (-d / 20)
		a = np.abs(z) + 1e-20
		G.append(np.log(a.mean()) - np.log(a).mean())
	return snrs, np.array(G)


_WADA = None


def level(mid):
	global _WADA
	if _WADA is None:
		_WADA = _wada_table()
	f = {'rms_db': float(20 * np.log10(np.sqrt((mid ** 2).mean()) + 1e-12))}
	e = _frame_db(mid, 400)
	f['dyn_range_db'] = float(np.percentile(e, 95) - np.percentile(e, 5))
	z = mid / (np.abs(mid).max() + 1e-12)
	a = np.abs(z) + 1e-20
	g = np.log(a.mean()) - np.log(a).mean()
	snrs, G = _WADA
	f['wada_snr'] = float(np.interp(g, G, snrs)) if G[0] < G[-1] else float(np.interp(-g, -G, snrs))
	return f


CONTENT = ('loudnessPeaksPerSec', 'VoicedSegmentsPerSec', 'MeanVoicedSegmentLengthSec', 'StddevVoicedSegmentLengthSec',
		   'MeanUnvoicedSegmentLength', 'StddevUnvoicedSegmentLength')


def family(name):
	if name.startswith(('gcc_', 'ild_', 'ipd_', 'msc_', 'iacc_', 'sac5_')):
		return 'spatial-interaural'
	if name.startswith(('cdr_', 'decay_', 'early_late', 'tail_', 'n_free_decays')):
		return 'room'
	if name.startswith('mod_') or name == 'praat_voiced_frac' or any(name.endswith(c) for c in CONTENT):
		return 'content-ish'
	if name.startswith(('rms_', 'dyn_range', 'wada_')) or name.endswith(('equivalentSoundLevel_dBp',)):
		return 'level-noise'
	return 'speaker-paralinguistic'  # eGeMAPS-88 (rest), eGeMAPS-18, MFCC, LTAS


def clip_features(sig, mic_dist, with_spectral=True):
	sig = np.asarray(sig, dtype=np.float64)
	L, R = sig[:, 0] - sig[:, 0].mean(), sig[:, 1] - sig[:, 1].mean()
	mid = 0.5 * (L + R)
	Zl, Zr, Zm = _stft(L), _stft(R), _stft(mid)
	f = {}
	f.update(interaural(L, R, Zl, Zr))
	f.update(cdr(Zl, Zr, mic_dist))
	f.update(room(mid, Zm))
	if with_spectral:
		f.update(spectral(mid))
	f.update(level(mid))
	return f


def mono_features(x):
	""" CLEAN mono clip: the spectral / paralinguistic family only (eGeMAPS-88, MFCC, LTAS, Praat) + level """
	x = np.asarray(x, dtype=np.float64); x = x - x.mean()
	f = spectral(x); f.update(level(x))
	return f
