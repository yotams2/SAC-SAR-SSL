"""RealMAN DRR labels (Yotam 12-11 spec, go 12-12; REPORT-ONLY). One scene of one split, node-local; raw archives deleted after extraction.
DRR = 10 log10(E_dp / E_res), E_res = energy of (channel-0 clean recording - dp_speech), both at 48 kHz, whole static utterance
(also on the probe's centred 4.112-s crop). Checks per clip: best lag of dp vs ch0 (+-20 ms) and LS gain g = <x,dp>/<dp,dp> (dp used as
given); noise floor = 5th percentile of 50-ms frame power of ch0 x n samples -> share of E_res and the noise-corrected DRR.
Out: <OUT>/<split>_<scene>.jsonl (+ .done). Never writes audio to /scratch200.
usage: python stage_drr.py SPLIT SCENE OUT LOCAL PROBE_META"""
import glob, json, os, shutil, subprocess, sys, time
import numpy as np, soundfile as sf
from stage_scene import BSDTAR, URL, du
FS = 48000


def fetch(rp, local):
	arc = os.path.join(local, 'a.rar')
	r = subprocess.run(['curl', '-sfL', '--retry', '20', '--retry-delay', '20', '--retry-all-errors', '--speed-limit', '1000000', '--speed-time', '300',
	                    URL + rp, '-o', arc, '-w', '%{size_download} %{time_total}'], capture_output=True, text=True, check=True)
	return arc, r.stdout.split()


def extract(arc, dst, keep):
	ls = subprocess.run([BSDTAR, '-tf', arc], capture_output=True, text=True, check=True).stdout.split('\n')
	want = [p for p in ls if keep(p)]
	open(arc + '.lst', 'w').write('\n'.join(want) + '\n')
	os.makedirs(dst, exist_ok=True)
	subprocess.run([BSDTAR, '-xf', arc, '-C', dst, '-T', arc + '.lst'], check=True)
	return len(ls), len(want)


def main(split, scene, out, local, probe_meta):
	t0 = time.time()
	L = os.path.join(local, f'drr_{split}_{scene}'); os.makedirs(L, exist_ok=True); os.makedirs(out, exist_ok=True)
	assert not os.path.realpath(L).startswith('/scratch200'), L
	done = os.path.join(out, f'{split}_{scene}.done')
	if os.path.exists(done): print('done already'); return
	crop = {}
	for l in open(probe_meta):
		m = json.loads(l)
		if m['scene'] == scene: crop[m['stem']] = m['start'] * 3
	dpr = f'{split}/dp_speech/{scene}.rar'
	mar = f'{split}/ma_speech/{scene}.rar' if split == 'train' else f'{split}_raw/ma_speech/{scene}.rar'
	st = dict(split=split, scene=scene)
	arc, (nb, tt) = fetch(dpr, L); st['dp_gb'] = int(nb) / 1e9
	st['dp_members'], st['dp_extracted'] = extract(arc, os.path.join(L, 'dp'), lambda p: '/static/' in p and p.endswith('.flac')); os.remove(arc)
	arc, (nb, tt) = fetch(mar, L); st['ma_gb'], st['ma_s'] = int(nb) / 1e9, float(tt)
	st['ma_members'], st['ma_extracted'] = extract(arc, os.path.join(L, 'ma'), lambda p: '/static/' in p and p.endswith('_CH0.flac'))
	st['local_peak_gb'] = du(L) / 1e9; os.remove(arc)
	dp = {os.path.basename(p)[:-5]: p for p in glob.glob(os.path.join(L, 'dp', '**', '*.flac'), recursive=True)}
	ch = {os.path.basename(p)[:-9]: p for p in glob.glob(os.path.join(L, 'ma', '**', '*_CH0.flac'), recursive=True)}
	st['n_dp'], st['n_ch0'], st['n_both'] = len(dp), len(ch), len(set(dp) & set(ch))
	rows = []
	for s in sorted(set(dp) & set(ch)):
		x, f1 = sf.read(ch[s], dtype='float64'); d, f2 = sf.read(dp[s], dtype='float64')
		assert f1 == f2 == FS and x.ndim == d.ndim == 1, (s, f1, f2, x.shape, d.shape)
		n = min(len(x), len(d)); x, d = x[:n], d[:n]
		K = 1 << int(np.ceil(np.log2(2 * n))); cc = np.fft.irfft(np.fft.rfft(x, K) * np.conj(np.fft.rfft(d, K)), K)
		m = int(0.02 * FS); lag = int(np.argmax(np.concatenate([cc[-m:], cc[:m + 1]]))) - m
		Ed = float(d @ d); g = float(x @ d / Ed) if Ed > 0 else float('nan'); r = x - d; Er = float(r @ r)
		c0, cm = float(cc[0]), float(cc[lag % K]); ds = np.roll(d, lag); rs = x - ds; drr_lag = 10 * np.log10(Ed / float(rs @ rs))
		corr0 = c0 / np.sqrt(Ed * float(x @ x))  # normalised zero-lag correlation
		fr = 2400; P = (x[: n // fr * fr].reshape(-1, fr) ** 2).mean(1); pn = float(np.percentile(P, 5)); En = pn * n
		row = dict(stem=s, n=n, lag=lag, cc0_over_peak=c0 / cm if cm else None, corr0=corr0, drr_at_lag=drr_lag, gain=g, drr=10 * np.log10(Ed / Er), noise_share=En / Er,
		           drr_nc=10 * np.log10(Ed / (Er - En)) if Er > En else None, dp_level_db=10 * np.log10(Ed / n + 1e-30), x_level_db=10 * np.log10(x @ x / n + 1e-30))
		if s in crop:
			a = crop[s]; b = a + 3 * 65792; dd, rr = d[a:b], r[a:b]
			row['drr_crop'] = 10 * np.log10((dd @ dd) / (rr @ rr)) if rr @ rr > 0 else None
		rows.append(row)
	with open(os.path.join(out, f'{split}_{scene}.jsonl'), 'w') as fh:
		for r in rows: fh.write(json.dumps(r) + '\n')
	if rows:
		v = np.array([r['drr'] for r in rows]); st.update(n_rows=len(rows), drr_median=float(np.median(v)), drr_p5_p95=np.percentile(v, [5, 95]).tolist(),
			lag_nonzero=int(sum(r['lag'] != 0 for r in rows)), gain_median=float(np.median([r['gain'] for r in rows])),
			noise_share_median=float(np.median([r['noise_share'] for r in rows])), n_probe=sum(r['stem'] in crop for r in rows), n_probe_wanted=len(crop))
	shutil.rmtree(L, ignore_errors=True); st['seconds'] = time.time() - t0
	json.dump(st, open(done, 'w')); print('[drr]', json.dumps(st), flush=True)


if __name__ == '__main__':
	main(*sys.argv[1:6])
