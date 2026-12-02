import glob, sys, time, os
import numpy as np, soundfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F
fs = sorted(glob.glob('/scratch200/yotams2/SAC-SAR-SSL/data/MicSig/simu_ds/train/R1*/[0-9]*.wav'))
fs = [f for f in fs if not f.endswith('_dp.wav')][:6]
d = []
for f in fs:
	z = np.load(f.replace('.wav', '_info.npz')); d.append(np.linalg.norm(z['mic_pos'][0] - z['mic_pos'][1]))
print('mic distances', np.round(d, 4), 'array_scale', float(z['array_scale']), 'type', str(z['array_type']))
for f in fs:
	x, sr = soundfile.read(f); t0 = time.time()
	r = F.clip_features(x, float(np.median(d)))
	print(os.path.basename(os.path.dirname(f)), os.path.basename(f), x.shape, f'{time.time() - t0:.2f}s', len(r), 'feats; NaN', [k for k, v in r.items() if not np.isfinite(v)][:8])
z = np.load(fs[-1].replace('.wav', '_info.npz'))
print({k: round(r[k], 4) for k in ('gcc_lag', 'gcc_peak', 'ild_b3', 'msc_b2', 'iacc_80ms', 'cdr_b1', 'decay_t60', 'early_late_db', 'tail_flatness', 'mod_4_16', 'wada_snr', 'rms_db', 'praat_voiced_frac')})
eg = [k for k in r if k.startswith('egemaps88_')]; print(len(eg), eg[:4])
print('labels: TDOA', float(z['TDOA']), 'T60', float(z['T60_edc']), 'DRR', float(z['DRR']), 'SNR', float(z['SNR']))
from collections import Counter; print(Counter(F.family(k) for k in r))
