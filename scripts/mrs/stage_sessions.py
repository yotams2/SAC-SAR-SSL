"""MRSSpeech Step 0a staging (decisions 12-08 23:17). For each session in SESSIONS (one per line), download the selected
STATIC >= 4 s segments (segments.tsv from select_segments.py) + their trajectory .npy to node-local LOCAL, resample
48 kHz float32 stereo -> 16 kHz int16 stereo, and write one tar per session to OUT/shards/<session>.tar (atomic rename);
raw audio never touches /scratch200 and is deleted after each session.

Tar members: <session>/<item>.wav (16 kHz int16, channel order as in the source file), <session>/<item>.npy (the
trajectory as published: float64 (T, 5) = x, y, z [m], t [ms, session clock], UWB tag), <session>/segments.jsonl.
Per-segment metadata row = the segments.tsv row + n16 (samples), src_sr, src_ch, src_dur, peak (pre-quantisation),
n_clip (|x| >= 1 after resampling), traj_n, traj_t0_s / traj_t1_s (trajectory clock), traj_mean (xyz),
traj_maxdev (m, max distance from the mean). Clock mapping: audio sample k of a segment <-> trajectory time
t_ms / 1000 = start + k / 16000 (audio is cut from the session at `start`; Step 0b measures any residual lag).

Token: read from $HF_TOKEN_FILE (default $HF_HOME/token); never printed. No token -> refuses unless ALLOW_ANON=1 (smoke).
usage: python stage_sessions.py SEGMENTS_TSV SESSIONS_FILE OUT LOCAL
"""
import io
import json
import os
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.request

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF

REPO = 'https://huggingface.co/datasets/MRSAudio/MRSAudio/resolve/main/'
SR_IN, SR_OUT = 48000, 16000


def token():
    p = os.environ.get('HF_TOKEN_FILE') or os.path.join(os.environ.get('HF_HOME', os.path.expanduser('~/.cache/huggingface')), 'token')
    if os.path.isfile(p):
        t = open(p).read().strip()
        if t:
            return t
    if os.environ.get('ALLOW_ANON') == '1':
        print('[stage] no token: anonymous (smoke only)', flush=True)
        return None
    sys.exit(f'[stage] no HF token at {p} (set HF_TOKEN_FILE); refusing (ALLOW_ANON=1 for a smoke test)')


def fetch(path, dst, tok, tries=8):
    req = urllib.request.Request(REPO + urllib.request.quote(path))
    if tok:
        req.add_unredirected_header('Authorization', 'Bearer ' + tok)  # sent to huggingface.co only, not to the CDN redirect
    for i in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(dst, 'wb') as f:
                shutil.copyfileobj(r, f, 1 << 20)
            return
        except urllib.error.HTTPError as e:
            wait = int(e.headers.get('Retry-After') or 0) or min(300, 10 * 2 ** i)
            print(f'[stage] HTTP {e.code} on {path}; retry in {wait} s', flush=True)
            time.sleep(wait)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            print(f'[stage] {type(e).__name__} on {path}; retry', flush=True)
            time.sleep(min(120, 5 * 2 ** i))
    raise RuntimeError(f'failed to fetch {path}')


def load_npy(p):
    a = np.load(p, allow_pickle=False)
    assert a.ndim == 2 and a.shape[1] == 5, a.shape
    return a


def main(seg_tsv, sess_file, out, local):
    tok = token()
    rows = [l.rstrip('\n').split('\t') for l in open(seg_tsv)]
    cols, rows = rows[0], rows[1:]
    by = {}
    for r in rows:
        g = dict(zip(cols, r))
        by.setdefault(g['session'], []).append(g)
    os.makedirs(os.path.join(out, 'shards'), exist_ok=True)
    for sess in open(sess_file).read().split():
        dst = os.path.join(out, 'shards', sess + '.tar')
        if os.path.exists(dst):
            print(f'[stage] {sess}: exists, skip', flush=True)
            continue
        t0 = time.time()
        L = os.path.join(local, sess)
        os.makedirs(L, exist_ok=True)
        meta = []
        tmp = os.path.join(local, sess + '.tar')
        with tarfile.open(tmp, 'w') as tf:
            for g in by.get(sess, []):
                wraw, nraw = os.path.join(L, 'raw.wav'), os.path.join(L, g['item'] + '.npy')
                fetch(g['wav_fn'], wraw, tok)
                fetch(g['pos_fn'], nraw, tok)
                x, sr = sf.read(wraw, dtype='float32', always_2d=True)
                assert sr == SR_IN and x.shape[1] == 2, (sess, g['item'], sr, x.shape)
                y = AF.resample(torch.from_numpy(x.T.copy()), SR_IN, SR_OUT).numpy().T
                peak = float(np.abs(y).max())
                n_clip = int((np.abs(y) >= 1.0).sum())
                q = np.clip(np.round(y * 32767.0), -32768, 32767).astype(np.int16)
                buf = io.BytesIO()
                sf.write(buf, q, SR_OUT, subtype='PCM_16', format='WAV')
                ti = tarfile.TarInfo(f'{sess}/{g["item"]}.wav')
                ti.size = buf.getbuffer().nbytes
                buf.seek(0)
                tf.addfile(ti, buf)
                tr = load_npy(nraw)
                tf.add(nraw, arcname=f'{sess}/{g["item"]}.npy')
                m = {k: g[k] for k in cols}
                m['ear_pos'] = json.loads(g['ear_pos'])
                for k in ('room',):
                    m[k] = int(m[k])
                for k in ('start', 'stop', 'dur'):
                    m[k] = float(m[k])
                mean = tr[:, :3].mean(0) if len(tr) else np.full(3, np.nan)
                m.update(n16=int(q.shape[0]), src_sr=sr, src_ch=int(x.shape[1]), src_dur=round(x.shape[0] / sr, 4),
                         peak=round(peak, 5), n_clip=n_clip, traj_n=int(len(tr)),
                         traj_t0_s=float(tr[0, 3] / 1000) if len(tr) else None,
                         traj_t1_s=float(tr[-1, 3] / 1000) if len(tr) else None,
                         traj_mean=[round(float(v), 4) for v in mean],
                         traj_maxdev=round(float(np.linalg.norm(tr[:, :3] - mean, axis=1).max()), 4) if len(tr) else None,
                         traj_tags=sorted({int(v) for v in tr[:, 4]}) if len(tr) else [])
                meta.append(m)
                os.remove(wraw)
                os.remove(nraw)
            js = ('\n'.join(json.dumps(m) for m in meta) + '\n').encode()
            ti = tarfile.TarInfo(f'{sess}/segments.jsonl')
            ti.size = len(js)
            tf.addfile(ti, io.BytesIO(js))
        shutil.copyfile(tmp, dst + '.part')
        os.replace(dst + '.part', dst)
        os.remove(tmp)
        shutil.rmtree(L, ignore_errors=True)
        print(f'[stage] {sess}: {len(meta)} segs, {os.path.getsize(dst) / 1e6:.1f} MB, {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:5])
