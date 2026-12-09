"""RealMAN pilot Step 0a/0b (Yotam 12-09 ~08:05; decisions 08:08): stage ONE scene archive, node-local.

speech archive: extract the STATIC utterances' channels 0, 9..16 (48 kHz mono FLAC each), then
  - check (0b): GCC-PHAT TDOA at 16 kHz for the four 12-cm diameters (9-13, 10-14, 11-15, 12-16) and for the
    centre pairs (0, m), m = 9..16 (to locate each ring-2 mic), vs the labels (az, el, distance) -> per-clip rows in
    <OUT>/check/<split>_<scene>.jsonl;
  - keep (0a): pair 9-13 only, resampled to 16 kHz, int16, channel 0 = mic 9, channel 1 = mic 13, whole utterance, in
    <OUT>/shards/<split>_<scene>.tar (members <stem>.wav) + <split>_<scene>.jsonl (stem, split, scene, speaker, az, el,
    dist, dur, tdoa_s = geometric TDOA 9-13 in OUR convention (|s - m13| - |s - m9|) / c, > 0 when mic 9 is nearer).
noise archive (train/ma_noise): channels 9 and 13 only -> 16 kHz int16 stereo, <OUT>/noise/<scene>.tar.
Raw archive + extracted FLACs live under LOCAL and are deleted (archive right after extraction). Disk use is logged.
Geometry = audiowu_high_array_geometry (RealMAN baselines/SSL/utils_.py): ring 2 r = 6 cm, mic 9 at +x, CCW 45 deg.
Labels: dataset CSVs (*_static_source_location.csv), azimuth CCW from +x (verified on LivingRoom2 12-09, offset +1 deg).
No token: anonymous downloads (RealMAN is ungated).
usage: python stage_scene.py SPLIT KIND SCENE REPO_PATH OUT LOCAL INFO_DIR
"""
import csv
import glob
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import time

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

BSDTAR = '/powerapps/share/rocky9/mamba/miniforge3/bin/bsdtar'
URL = 'https://huggingface.co/datasets/AISHELL/RealMAN/resolve/main/'
C, FS = 343.0, 16000
R = 0.03
POS = {0: np.zeros(3)}
for base, r in ((1, R), (9, 2 * R), (17, 3 * R)):
    for k in range(8):
        a = 2 * math.pi * k / 8
        POS[base + k] = np.array([r * math.cos(a), r * math.sin(a), 0.0])
DIAM = [(9, 13), (10, 14), (11, 15), (12, 16)]
CENTRE = [(0, m) for m in range(9, 17)]


def du(p):
    return int(subprocess.run(['du', '-sb', p], capture_output=True, text=True).stdout.split()[0]) if os.path.exists(p) else 0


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
    return -(int(np.argmax(cc)) - m) / (FS * interp)  # TDOA = t_b - t_a, > 0 when a leads


def src_xyz(az_deg, el_deg, dist):
    az, el = math.radians(az_deg), math.radians(el_deg)
    return np.array([dist * math.cos(el) * math.cos(az), dist * math.cos(el) * math.sin(az), dist * math.sin(el)])


def geo(s, a, b):
    return (np.linalg.norm(s - POS[b]) - np.linalg.norm(s - POS[a])) / C


def load_labels(info_dir):
    lab = {}
    csv.field_size_limit(10 ** 9)
    for fn in glob.glob(os.path.join(info_dir, '*_static_source_location.csv')):
        for r in csv.DictReader(open(fn)):
            stem = os.path.basename(r['filename'])[:-5]
            lab[stem] = dict(az=float(r['angle(°)']), el=float(r['ele']), dist=float(r['distance']), csv_path=r['filename'])
    return lab


def to16(x):
    return resample_poly(x, 1, 3).astype(np.float32)


def int16_wav(x2):
    q = np.clip(np.round(x2 * 32767.0), -32768, 32767).astype(np.int16)
    b = io.BytesIO()
    sf.write(b, q, FS, subtype='PCM_16', format='WAV')
    return b.getvalue(), int((np.abs(x2) >= 1.0).sum())


def add(tf, name, data):
    ti = tarfile.TarInfo(name)
    ti.size = len(data)
    tf.addfile(ti, io.BytesIO(data))


def main(split, kind, scene, repo_path, out, local, info_dir):
    t0 = time.time()
    tag = f'{split}_{scene}' if kind == 'speech' else scene
    L = os.path.join(local, tag)
    os.makedirs(L, exist_ok=True)
    for d in ('shards', 'check', 'noise', 'logs'):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    done = os.path.join(out, 'logs', f'{kind}_{tag}.done')
    if os.path.exists(done):
        print(f'[stage] {kind} {tag}: done already', flush=True)
        return
    arc = os.path.join(L, 'a.rar')
    r = subprocess.run(['curl', '-sfL', '-C', '-', '--retry', '20', '--retry-delay', '20', '--retry-all-errors', '--speed-limit', '1000000', '--speed-time', '300', URL + repo_path, '-o', arc,
                        '-w', '%{size_download} %{time_total} %{speed_download}'], capture_output=True, text=True, check=True)
    nbytes, tdl, spd = r.stdout.split()
    print(f'[stage] {kind} {tag}: downloaded {int(nbytes) / 1e9:.2f} GB in {float(tdl):.0f} s ({float(spd) / 1e6:.0f} MB/s)', flush=True)
    listing = subprocess.run([BSDTAR, '-tf', arc], capture_output=True, text=True, check=True).stdout.split('\n')
    if kind == 'speech':
        chans = {0} | set(range(9, 17))
        want = [p for p in listing if '/static/' in p and p.endswith('.flac') and any(p.endswith(f'_CH{c}.flac') for c in chans)]
    else:
        want = [p for p in listing if p.endswith('_CH9.flac') or p.endswith('_CH13.flac')]
    lst = os.path.join(L, 'want.txt')
    open(lst, 'w').write('\n'.join(want) + '\n')
    x = os.path.join(L, 'x')
    os.makedirs(x, exist_ok=True)
    subprocess.run([BSDTAR, '-xf', arc, '-C', x, '-T', lst], check=True)
    peak = du(L)
    os.remove(arc)
    print(f'[stage] {kind} {tag}: {len(listing)} members, extracted {len(want)}; node-local peak {peak / 1e9:.2f} GB', flush=True)
    stats = dict(split=split, kind=kind, scene=scene, archive=repo_path, archive_gb=int(nbytes) / 1e9,
                 n_members=len(listing), n_extracted=len(want), local_peak_gb=peak / 1e9)
    if kind == 'speech':
        lab = load_labels(info_dir)
        files9 = sorted(glob.glob(os.path.join(x, '**', '*_CH9.flac'), recursive=True))
        tarp = os.path.join(out, 'shards', f'{tag}.tar')
        meta, chk, nolab, nclip, skipped = [], [], 0, 0, 0
        with tarfile.open(tarp + '.part', 'w') as tf:
            for f9 in files9:
                stem = os.path.basename(f9)[:-9]
                if stem not in lab:
                    nolab += 1
                    continue
                lb = lab[stem]
                sig = {}
                ok = True
                for c in sorted(chans):
                    p = f9[:-8] + f'CH{c}.flac'
                    if not os.path.exists(p):
                        ok = False
                        break
                    s, sr = sf.read(p, dtype='float32')
                    assert sr == 48000, (p, sr)
                    sig[c] = to16(s)
                if not ok:
                    skipped += 1
                    continue
                n = min(len(v) for v in sig.values())
                s = src_xyz(lb['az'], lb['el'], lb['dist'])
                row = dict(stem=stem, az=lb['az'], el=lb['el'], dist=lb['dist'], dur=n / FS, tau={}, geo={})
                for a, b in DIAM + CENTRE:
                    row['tau'][f'{a}-{b}'] = gcc_tau(sig[a][:n], sig[b][:n])
                    row['geo'][f'{a}-{b}'] = geo(s, a, b)
                chk.append(row)
                wav, ncl = int16_wav(np.stack([sig[9][:n], sig[13][:n]], 1))
                nclip += ncl
                add(tf, f'{stem}.wav', wav)
                spk = lb['csv_path'].split('/')[4]
                meta.append(dict(stem=stem, split=split, scene=scene, speaker=spk, az=lb['az'], el=lb['el'], dist=lb['dist'],
                                 dur=n / FS, tdoa_s=geo(s, 9, 13), csv_path=lb['csv_path']))
            add(tf, 'meta.jsonl', ('\n'.join(json.dumps(m) for m in meta) + '\n').encode())
        os.replace(tarp + '.part', tarp)
        with open(os.path.join(out, 'check', f'{tag}.jsonl'), 'w') as f:
            for row in chk:
                f.write(json.dumps(row) + '\n')
        stats.update(n_static=len(meta), n_without_label=nolab, n_missing_channel=skipped, n_clipped_samples=nclip,
                     hours=sum(m['dur'] for m in meta) / 3600, shard_gb=os.path.getsize(tarp) / 1e9)
        w1 = {}
        for a, b in DIAM:
            e = np.array([abs(r['tau'][f'{a}-{b}'] - r['geo'][f'{a}-{b}']) for r in chk])
            w1[f'{a}-{b}'] = float(np.mean(e < 1 / FS)) if len(e) else None
        stats['within1_16k'] = w1
    else:
        files = sorted(glob.glob(os.path.join(x, '**', '*_CH9.flac'), recursive=True))
        tarp = os.path.join(out, 'noise', f'{scene}.tar')
        meta, tot = [], 0.0
        with tarfile.open(tarp + '.part', 'w') as tf:
            for f9 in files:
                f13 = f9[:-8] + 'CH13.flac'
                a, sr = sf.read(f9, dtype='float32')
                b, sr2 = sf.read(f13, dtype='float32')
                assert sr == sr2 == 48000
                n = min(len(a), len(b))
                a, b = to16(a[:n]), to16(b[:n])
                wav, _ = int16_wav(np.stack([a, b], 1))
                stem = os.path.basename(f9)[:-9]
                add(tf, f'{stem}.wav', wav)
                meta.append(dict(stem=stem, scene=scene, dur=len(a) / FS, rel=os.path.relpath(f9, x)))
                tot += len(a) / FS
            add(tf, 'meta.jsonl', ('\n'.join(json.dumps(m) for m in meta) + '\n').encode())
        os.replace(tarp + '.part', tarp)
        stats.update(n_files=len(meta), hours=tot / 3600, shard_gb=os.path.getsize(tarp) / 1e9)
    shutil.rmtree(L, ignore_errors=True)
    stats['seconds'] = time.time() - t0
    json.dump(stats, open(done, 'w'))
    print(f'[stage] {kind} {tag}: {json.dumps(stats)}', flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:8])
