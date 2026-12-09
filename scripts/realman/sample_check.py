"""RealMAN feasibility (Yotam 12-09 07:40; FEASIBILITY ONLY): on the static clips of ONE scene archive (extracted
channels only), check (1) file format, (2) the array geometry / azimuth convention: GCC-PHAT TDOA of the four
12-cm diameter pairs of the 6-cm ring (mics 9-13, 10-14, 11-15, 12-16; axes 0 / 45 / 90 / 135 deg in
audiowu_high_array_geometry, RealMAN repo baselines/SSL/utils_.py) vs the geometric TDOA from the labels
(az, el, distance), under azimuth hypotheses az_geo = s * az_label + offset (s = +-1, offset 0..359 deg).
Our TDOA convention (utils_simu_rir_sig): TDOA = (|src - mic_b| - |src - mic_a|) / c for the pair (a, b),
positive when mic a is nearer (a leads).
usage: python sample_check.py EXTRACT_DIR LOCATION_CSV OUT_JSON
"""
import csv
import glob
import json
import math
import os
import sys

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

C, FS = 343.0, 16000
R = 0.03
POS = {0: (0.0, 0.0, 0.0)}
for base, r in ((1, R), (9, 2 * R), (17, 3 * R)):
    for k in range(8):
        a = 2 * math.pi * k / 8
        POS[base + k] = (r * math.cos(a), r * math.sin(a), 0.0)
PAIRS = [(9, 13), (10, 14), (11, 15), (12, 16)]


def gcc_tau(a, b, interp=16, maxlag=0.6e-3):
    n = 1 << int(np.ceil(np.log2(len(a) * 2)))
    A, B = np.fft.rfft(a, n), np.fft.rfft(b, n)
    cs = A * np.conj(B)
    cs /= np.abs(cs) + 1e-12
    f = np.fft.rfftfreq(n, 1 / FS)
    cs[(f < 200) | (f > 4000)] = 0
    cc = np.fft.irfft(cs, n * interp)
    m = int(maxlag * FS * interp)
    cc = np.concatenate([cc[-m:], cc[:m + 1]])
    # irfft(A B*) peaks at -(t_b - t_a): a leads by D -> peak at -D; return TDOA = t_b - t_a (> 0 when a leads)
    return -(int(np.argmax(cc)) - m) / (FS * interp)


def geo_tdoa(az, el, dist, a, b):
    s = np.array([dist * math.cos(el) * math.cos(az), dist * math.cos(el) * math.sin(az), dist * math.sin(el)])
    return (np.linalg.norm(s - np.array(POS[b])) - np.linalg.norm(s - np.array(POS[a]))) / C


def self_test():
    rng = np.random.default_rng(0)
    s = rng.standard_normal(FS * 2)
    D = 3  # b = a delayed by 3 samples -> a leads -> TDOA = +3 / FS
    t = gcc_tau(s[D:], s[:-D])
    assert abs(t - D / FS) < 1 / (FS * 16) + 1e-9, t
    return t


def main(ext, loc_csv, out):
    st = self_test()
    lab = {}
    csv.field_size_limit(10 ** 9)
    for r in csv.DictReader(open(loc_csv)):
        lab[os.path.basename(r['filename']).replace('.flac', '')] = (float(r['angle(°)']), float(r['ele']), float(r['distance']))
    files = sorted(glob.glob(os.path.join(ext, '**', '*_CH9.flac'), recursive=True))
    info = sf.info(files[0]) if files else None
    rows, miss = [], 0
    for f9 in files:
        stem = os.path.basename(f9).replace('_CH9.flac', '')
        if stem not in lab:
            miss += 1
            continue
        az, el, dist = lab[stem]
        rec = dict(stem=stem, az=az, el=el, dist=dist, tau={})
        for a, b in PAIRS:
            xa, sa = sf.read(f9.replace('_CH9.', f'_CH{a}.'), dtype='float32')
            xb, _ = sf.read(f9.replace('_CH9.', f'_CH{b}.'), dtype='float32')
            if sa != FS:
                xa, xb = resample_poly(xa, FS, sa), resample_poly(xb, FS, sa)
            rec['tau'][f'{a}-{b}'] = gcc_tau(xa, xb)
        rows.append(rec)

    def errs(s, off):
        e = []
        for r in rows:
            azg = math.radians(s * r['az'] + off)
            for a, b in PAIRS:
                e.append(abs(r['tau'][f'{a}-{b}'] - geo_tdoa(azg, math.radians(r['el']), r['dist'], a, b)))
        return e

    best = sorted((float(np.median(errs(s, off))), s, off) for s in (1, -1) for off in range(360))
    s, off = best[0][1], best[0][2]
    per_pair = {}
    for a, b in PAIRS:
        g = [geo_tdoa(math.radians(s * r['az'] + off), math.radians(r['el']), r['dist'], a, b) for r in rows]
        t = [r['tau'][f'{a}-{b}'] for r in rows]
        e = np.abs(np.array(t) - np.array(g))
        sg = [np.sign(x) == np.sign(y) for x, y in zip(t, g) if abs(y) > 0.1e-3]
        per_pair[f'{a}-{b}'] = dict(median_abs_err_us=float(np.median(e) * 1e6), frac_err_lt_1sample16k=float(np.mean(e < 1 / FS)),
                                    sign_agree=float(np.mean(sg)) if sg else None, n_sign=len(sg))
    res = dict(self_test_tdoa_us=st * 1e6, n_static_clips=len(rows), n_ch9_files=len(files), n_without_label=miss,
               format=dict(samplerate=info.samplerate, subtype=info.subtype, channels=info.channels) if info else None,
               best=dict(sign=s, offset_deg=off, median_abs_err_us=best[0][0] * 1e6),
               next_best=[dict(sign=b[1], offset_deg=b[2], median_abs_err_us=b[0] * 1e6) for b in best[1:6]],
               identity_s1_off0_median_us=float(np.median(errs(1, 0)) * 1e6) if rows else None,
               per_pair=per_pair,
               az_label_range=[min(r['az'] for r in rows), max(r['az'] for r in rows)] if rows else None,
               clip_dur_s_p5_50_95=[float(np.percentile([sf.info(f).duration for f in files], q)) for q in (5, 50, 95)] if files else None)
    json.dump(res, open(out, 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:4])
