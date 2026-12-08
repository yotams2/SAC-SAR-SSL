"""MRSSpeech Step 0b label check = GATE (decisions 12-08 23:17).

Part A (static, staged tars): sample >= 300 STATIC segments with |lateral angle| > 30 deg (seeded, balanced over the
3 rooms, all splits), GCC-PHAT ITD on the 16 kHz stereo audio, compare its sign with the label's side; fit the ear
spacing (free field ITD = d/c sin(lat), and Woodworth ITD = a/c (lat + sin lat)) with a robust loss; residual scatter;
agreement per room / speaker / session; list systematically flipped sessions / speakers.
Part B (time alignment): N DYNAMIC segments >= 6 s (not staged: downloaded to node-local LOCAL, deleted after), framewise
GCC-PHAT ITD track vs the label-predicted ITD track (fitted d) over lags -2..+2 s; pooled optimum + per-segment optima.
Part C (conventions from the published prompts): agreement of the spatial_prompt words left / right / front / back with
the signs of x / y (the authors' own reading of their frame; context only).

Geometry: trajectory (x, y, z) relative to the ears; lateral angle lat = asin(x / |p|) (interaural-polar, +x = the
side tested); azimuth reported as atan2(x, y) (0 = +y). ITD convention: tau > 0 <=> channel 0 leads (sound reaches
channel 0 first).
Conventions tested: H1 = (channel 0 = left, +x = right)  <=>  tau > 0 when x < 0. Agreement under H1 = A; A <= 10 %
means the flipped pair. Audio alone fixes only the product of channel order and x sign; the absolute channel order is
taken from the WAV standard (channel 0 = left) and stated as an assumption.

usage: python label_check.py SHARDS_DIR META_DIR OUT_DIR LOCAL [N_STATIC=600] [N_DYN=150]
"""
import collections
import io
import json
import math
import os
import random
import sys
import tarfile

import numpy as np
import soundfile as sf
from scipy.optimize import least_squares
from scipy.signal import resample_poly

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

C = 343.0
SR = 16000
SEED = 20261208
MAXLAG_S = 1.2e-3
INTERP = 16


def gcc_phat_frames(x, nfft=1024, hop=256, fmin=200.0, fmax=4000.0, sr=SR):
    """Return per-frame PHAT cross-spectra (frames x bins) restricted to [fmin, fmax], and frame energies."""
    w = np.hanning(nfft).astype(np.float32)
    n = 1 + max(0, (len(x) - nfft) // hop)
    idx = np.arange(nfft)[None, :] + hop * np.arange(n)[:, None]
    f0 = np.fft.rfft(x[idx, 0] * w, axis=1)
    f1 = np.fft.rfft(x[idx, 1] * w, axis=1)
    cs = f0 * np.conj(f1)
    cs /= np.abs(cs) + 1e-12
    freqs = np.fft.rfftfreq(nfft, 1 / sr)
    cs[:, (freqs < fmin) | (freqs > fmax)] = 0
    e = (np.abs(f0) ** 2 + np.abs(f1) ** 2).sum(1)
    return cs, e


def tau_from_cs(cs_mean, nfft=1024, sr=SR):
    """Peak lag (s) of the averaged PHAT cross-spectrum within +-MAXLAG_S; tau > 0 <=> channel 0 leads.
    Also returns the peak-to-mean ratio of |cc| (reliability)."""
    cc = np.fft.irfft(cs_mean, n=nfft * INTERP)
    m = int(MAXLAG_S * sr * INTERP)
    cc = np.concatenate([cc[-m:], cc[:m + 1]])  # lags -m..m (in 1 / (sr * INTERP) s)
    k = int(np.argmax(cc))
    # irfft of X0 X1* peaks at n = -(t1 - t0): channel 1 delayed by D (channel 0 leads) -> peak at -D.
    # Return tau = -lag so that tau > 0 <=> channel 0 leads (checked by self_test()).
    tau = -(k - m) / (sr * INTERP)
    return tau, float(cc[k] / (np.abs(cc).mean() + 1e-12))


def self_test():
    rng = np.random.default_rng(0)
    s = rng.standard_normal(SR * 2).astype(np.float32)
    D = 5  # samples: channel 1 = channel 0 delayed -> channel 0 leads -> tau = +5 / SR
    x = np.stack([s[D:], s[:-D]], 1)
    tau, _ = seg_tau(x)
    assert abs(tau - D / SR) < 1 / (SR * INTERP) + 1e-9, (tau, D / SR)
    return tau


def seg_tau(x, top=0.5):
    cs, e = gcc_phat_frames(x)
    if len(e) == 0:
        return float('nan'), 0.0
    keep = e >= np.quantile(e, 1 - top)
    return tau_from_cs(cs[keep].mean(0))


def lat_of(p):
    r = math.sqrt(sum(v * v for v in p)) + 1e-9
    return math.asin(max(-1.0, min(1.0, p[0] / r)))


def robust_fit(lat, itd, model):
    lat, itd = np.asarray(lat), np.asarray(itd)
    f = (lambda d: d[0] / C * np.sin(lat)) if model == 'free' else (lambda a: a[0] / C * (lat + np.sin(lat)))
    r = least_squares(lambda p: f(p) - itd, x0=[0.18 if model == 'free' else 0.09], loss='soft_l1', f_scale=60e-6)
    res = f(r.x) - itd
    return float(r.x[0]), res


def read_shards(shards):
    """Yield (session, meta rows) for every shard (reads only segments.jsonl)."""
    for fn in sorted(os.listdir(shards)):
        if not fn.endswith('.tar'):
            continue
        with tarfile.open(os.path.join(shards, fn)) as tf:
            sess = fn[:-4]
            rows = [json.loads(l) for l in tf.extractfile(f'{sess}/segments.jsonl').read().decode().splitlines() if l]
        yield sess, rows


def load_wav_from(shards, sess, item):
    with tarfile.open(os.path.join(shards, sess + '.tar')) as tf:
        x, sr = sf.read(io.BytesIO(tf.extractfile(f'{sess}/{item}.wav').read()), dtype='float32', always_2d=True)
    assert sr == SR
    return x


def part_a(shards, n_static, rng, out):
    pool = []
    for sess, rows in read_shards(shards):
        for m in rows:
            p = m['traj_mean']
            if m['traj_maxdev'] is None or m['traj_maxdev'] > 0.2:
                continue
            lat = lat_of(p)
            if abs(math.degrees(lat)) > 30:
                pool.append(dict(m, lat=lat))
    by_room = collections.defaultdict(list)
    for m in pool:
        by_room[m['room']].append(m)
    per = n_static // len(by_room)
    sample = []
    for room in sorted(by_room):
        L = by_room[room]
        rng.shuffle(L)
        sample += L[:per]
    rows = []
    for m in sample:
        x = load_wav_from(shards, m['session'], m['item'])
        tau, pk = seg_tau(x)
        rows.append(dict(session=m['session'], item=m['item'], room=m['room'], speaker=m['speaker'], split=m['split'],
                         x=m['traj_mean'][0], y=m['traj_mean'][1], z=m['traj_mean'][2], lat_deg=math.degrees(m['lat']),
                         tau_us=tau * 1e6, peak_ratio=pk))
    json.dump(rows, open(os.path.join(out, 'static_itd.json'), 'w'))
    return pool, rows


def agree(rows):
    # H1: channel 0 = left, +x = right  =>  tau > 0 (ch0 leads) when x < 0 (source on the left)
    return [((r['tau_us'] > 0) == (r['x'] < 0)) for r in rows if r['tau_us'] != 0]


def summarise_a(pool, rows, out, L):
    a = agree(rows)
    A = sum(a) / len(a)
    L.append(f'## Part A: static sign check\npool (STATIC, maxdev <= 0.2 m, |lat| > 30 deg): {len(pool)} segments; '
             f'sample {len(rows)} (rooms {dict(collections.Counter(r["room"] for r in rows))}, '
             f'{len({r["speaker"] for r in rows})} speakers, {len({r["session"] for r in rows})} sessions)')
    L.append(f'agreement under H1 (ch0 = left, +x = right): {A * 100:.1f} % ({sum(a)}/{len(a)})  '
             f'-> {"H1 holds" if A >= 0.5 else "flipped pair (ch0 = right or +x = left)"}')
    flip = A < 0.5
    ok = [(not v) if flip else v for v in a]
    Af = sum(ok) / len(ok)
    L.append(f'**GATE (>= 90 % after fixing conventions): agreement {Af * 100:.1f} % -> {"PASS" if Af >= 0.90 else "FAIL"}**')
    for key in ('room', 'speaker', 'session', 'split'):
        g = collections.defaultdict(list)
        for r, v in zip([r for r in rows if r['tau_us'] != 0], ok):
            g[r[key]].append(v)
        if key in ('room', 'split'):
            L.append(f'by {key}: ' + ', '.join(f'{k}: {sum(v) / len(v) * 100:.1f} % (n {len(v)})' for k, v in sorted(g.items(), key=lambda t: str(t[0]))))
        else:
            bad = [(k, sum(v), len(v)) for k, v in g.items() if len(v) >= 3 and sum(v) / len(v) < 0.5]
            low = [(k, sum(v), len(v)) for k, v in g.items() if len(v) >= 3 and 0.5 <= sum(v) / len(v) < 0.8]
            L.append(f'by {key}: {len(g)} groups; systematically flipped (n >= 3, agreement < 50 %): {sorted(bad) or "none"}; '
                     f'weak (50-80 %): {sorted(low) or "none"}')
            open(os.path.join(out, f'agree_by_{key}.tsv'), 'w').write(
                f'{key}\tn\tagree\n' + ''.join(f'{k}\t{len(v)}\t{sum(v) / len(v):.3f}\n' for k, v in sorted(g.items())))
    # agreement as a function of |lat| and GCC reliability
    for lo, hi in ((30, 45), (45, 60), (60, 90)):
        s = [v for r, v in zip([r for r in rows if r['tau_us'] != 0], ok) if lo < abs(r['lat_deg']) <= hi]
        if s:
            L.append(f'  |lat| {lo}-{hi}: {sum(s) / len(s) * 100:.1f} % (n {len(s)})')
    pr = np.array([r['peak_ratio'] for r in rows if r['tau_us'] != 0])
    q = np.quantile(pr, 0.25)
    s = [v for v, p in zip(ok, pr) if p >= q]
    L.append(f'  GCC peak ratio >= Q1 ({q:.1f}): {sum(s) / len(s) * 100:.1f} % (n {len(s)}) [context]')
    # spacing fits on the agreeing convention
    sgn = -1.0 if flip else 1.0
    lat = np.radians([r['lat_deg'] for r in rows])
    itd = np.array([-sgn * r['tau_us'] * 1e-6 for r in rows])  # positive = source on +x side leads at its ear
    d, res = robust_fit(lat, itd, 'free')
    a, res_w = robust_fit(lat, itd, 'wood')
    for name, par, rr in (('free field d', d, res), ('Woodworth a', a, res_w)):
        mad = float(np.median(np.abs(rr - np.median(rr))))
        L.append(f'fit {name} = {par * 100:.1f} cm; residual median |r| {np.median(np.abs(rr)) * 1e6:.0f} us, MAD {mad * 1e6:.0f} us, '
                 f'RMS {np.sqrt(np.mean(rr ** 2)) * 1e6:.0f} us, |r| > 150 us {np.mean(np.abs(rr) > 150e-6) * 100:.1f} %')
    L.append(f'max |ITD| observed {np.max(np.abs(itd)) * 1e6:.0f} us (search window +-{MAXLAG_S * 1e6:.0f} us)')
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.scatter(np.sin(lat), itd * 1e6, s=6, c=[r['room'] for r in rows], cmap='viridis', alpha=0.7)
        g = np.linspace(-1, 1, 50)
        ax.plot(g, d / C * g * 1e6, 'k-', lw=1, label=f'free field d={d * 100:.1f} cm')
        ax.set_xlabel('sin(lateral angle), +x side')
        ax.set_ylabel('GCC-PHAT ITD (us), + = +x ear leads')
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(out, 'itd_vs_lat.png'), dpi=120)
    except Exception as e:  # plotting is context only
        L.append(f'(plot failed: {e})')
    return flip, d


def part_b(meta_dir, local, n_dyn, rng, flip, d, out, L):
    from stage_sessions import fetch, token
    tok = token()
    cand = []
    for fn in sorted(os.listdir(meta_dir)):
        for s in json.load(open(os.path.join(meta_dir, fn))):
            if s['spatial_prompt'].strip().strip('"').upper().startswith('[DYNAMIC') and s['stop'] - s['start'] >= 6:
                cand.append((s['scene'], fn[:-5], s))
    by = collections.defaultdict(list)
    for c in cand:
        by[c[0]].append(c)
    pick = []
    for room in sorted(by):
        rng.shuffle(by[room])
        pick += by[room][:n_dyn // len(by)]
    os.makedirs(local, exist_ok=True)
    lags = np.arange(-2.0, 2.0001, 0.05)
    err = np.zeros(len(lags))
    cnt = np.zeros(len(lags))
    best = []
    sgn = -1.0 if flip else 1.0
    for room, sess, s in pick:
        w, n = os.path.join(local, 'dyn.wav'), os.path.join(local, 'dyn.npy')
        fetch(s['wav_fn'], w, tok)
        fetch(s['pos_fn'], n, tok)
        x, sr = sf.read(w, dtype='float32', always_2d=True)
        tr = np.load(n)
        os.remove(w)
        os.remove(n)
        assert sr == 48000, sr
        x = resample_poly(x, 1, 3, axis=0).astype(np.float32)  # 48 -> 16 kHz, anti-aliased
        win, hop = int(0.5 * SR), int(0.05 * SR)
        t_a, tau_a = [], []
        for st in range(0, len(x) - win, hop):
            cs, e = gcc_phat_frames(x[st:st + win])
            if len(e) == 0:
                continue
            keep = e >= np.quantile(e, 0.5)
            tau, pk = tau_from_cs(cs[keep].mean(0))
            t_a.append((st + win / 2) / SR)
            tau_a.append(-sgn * tau)
        t_a, tau_a = np.array(t_a), np.array(tau_a)
        e_fr = np.array([np.sum(x[int((t - 0.25) * SR):int((t + 0.25) * SR)] ** 2) for t in t_a])
        v = e_fr >= np.quantile(e_fr, 0.4)
        t_l = tr[:, 3] / 1000 - s['start']
        latl = np.array([lat_of(p) for p in tr[:, :3]])
        itd_l = d / C * np.sin(latl)
        seg_err = []
        for i, L_ in enumerate(lags):
            pred = np.interp(t_a + L_, t_l, itd_l, left=np.nan, right=np.nan)
            ok = v & ~np.isnan(pred)
            if ok.sum() < 10:
                seg_err.append(np.nan)
                continue
            e_ = np.abs(pred[ok] - tau_a[ok])
            err[i] += e_.sum()
            cnt[i] += ok.sum()
            seg_err.append(float(np.median(e_)))
        seg_err = np.array(seg_err)
        if np.isfinite(seg_err).any():
            best.append(float(lags[int(np.nanargmin(seg_err))]))
    mean_err = err / np.maximum(cnt, 1)
    i0 = int(np.argmin(mean_err))
    z = int(np.argmin(np.abs(lags)))
    L.append(f'\n## Part B: time alignment ({len(pick)} DYNAMIC segments >= 6 s, rooms {dict(collections.Counter(p[0] for p in pick))}; '
             f'downloaded node-local, deleted)\npooled mean |ITD error| minimised at lag {lags[i0]:+.2f} s '
             f'({mean_err[i0] * 1e6:.0f} us; at lag 0: {mean_err[z] * 1e6:.0f} us). Lag > 0 = label leads audio '
             f'(audio at t matches label at t + lag).')
    b = np.array(best)
    L.append(f'per-segment best lag: median {np.median(b):+.2f} s, IQR [{np.quantile(b, .25):+.2f}, {np.quantile(b, .75):+.2f}], '
             f'|lag| <= 0.10 s: {np.mean(np.abs(b) <= 0.10) * 100:.0f} %')
    json.dump(dict(lags=lags.tolist(), mean_err_us=(mean_err * 1e6).tolist(), seg_best=best), open(os.path.join(out, 'lag_curve.json'), 'w'))


def part_c(meta_dir, pool, L):
    pm = {}
    for fn in sorted(os.listdir(meta_dir)):
        for s in json.load(open(os.path.join(meta_dir, fn))):
            pm[(fn[:-5], s['item_name'])] = s['spatial_prompt'].lower()
    lr, fb = [], []
    for m in pool:
        p = pm.get((m['session'], m['item']), '')
        x, y = m['traj_mean'][0], m['traj_mean'][1]
        hasl, hasr = 'left' in p, 'right' in p
        if hasl != hasr:
            lr.append(hasr == (x > 0))
        hasf, hasb = 'front' in p, 'back' in p
        if hasf != hasb and abs(y) > 0.3:
            fb.append(hasf == (y > 0))
    L.append(f'\n## Part C: published spatial_prompt words vs label signs (context; pool of Part A)\n'
             f'"right" <=> x > 0: {sum(lr) / max(1, len(lr)) * 100:.1f} % (n {len(lr)}); '
             f'"front" <=> y > 0 (|y| > 0.3 m): {sum(fb) / max(1, len(fb)) * 100:.1f} % (n {len(fb)})')


def main(shards, meta_dir, out, local, n_static=600, n_dyn=150):
    os.makedirs(out, exist_ok=True)
    rng = random.Random(SEED)
    t = self_test()
    L = [f'# MRSSpeech Step 0b label check (self-test: ch1 delayed 5 samples -> tau {t * 1e6:+.1f} us, expected +312.5)']
    L += [f'# settings (seed {SEED}; GCC-PHAT 200-4000 Hz, nfft 1024, top-50 % energy frames, x{INTERP} interp)']
    pool, rows = part_a(shards, int(n_static), rng, out)
    flip, d = summarise_a(pool, rows, out, L)
    part_c(meta_dir, pool, L)
    open(os.path.join(out, 'label_check.md'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L), flush=True)
    if int(n_dyn) > 0:
        n0 = len(L)
        part_b(meta_dir, local, int(n_dyn), rng, flip, d, out, L)
        open(os.path.join(out, 'label_check.md'), 'w').write('\n'.join(L) + '\n')
        print('\n'.join(L[n0:]), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
