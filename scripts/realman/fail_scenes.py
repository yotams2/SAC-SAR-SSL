"""RealMAN step 0b follow-up (12-09 15:10, diagnosis only): for the scenes failing the 9-13 rule, (a) refit the azimuth
mapping az' = s * az + off (s = +-1, off 0..359) on all 4 diameters -> within-1-sample rate after the fit; (b) where the
failures sit: by speaker, by azimuth position (2-deg clusters), by distance / elevation. usage: fail_scenes.py CHECK_DIR SCENES..."""
import glob, json, math, os, sys
import numpy as np
C, FS = 343.0, 16000
POS = {m: np.array([0.06 * math.cos(2 * math.pi * (m - 9) / 8), 0.06 * math.sin(2 * math.pi * (m - 9) / 8), 0.0]) for m in range(9, 17)}
D = [(9, 13), (10, 14), (11, 15), (12, 16)]
def geo(az, el, dist, a, b):
    az, el = math.radians(az), math.radians(el)
    s = np.array([dist * math.cos(el) * math.cos(az), dist * math.cos(el) * math.sin(az), dist * math.sin(el)])
    return (np.linalg.norm(s - POS[b]) - np.linalg.norm(s - POS[a])) / C
cdir = sys.argv[1]
meta = {}
for f in glob.glob('/scratch200/yotams2/realman/shards/*.tar'):
    pass
for sc in sys.argv[2:]:
    rows = []
    for fn in glob.glob(os.path.join(cdir, f'*_{sc}.jsonl')):
        rows += [json.loads(l) for l in open(fn)]
    print(f'===== {sc}: {len(rows)} clips', flush=True)
    best = []
    for s in (1, -1):
        for off in range(0, 360, 1):
            e = np.array([[abs(r['tau'][f'{a}-{b}'] - geo(s * r['az'] + off, r['el'], r['dist'], a, b)) for a, b in D] for r in rows])
            best.append((float(np.median(e)), s, off, [round(float(np.mean(e[:, k] < 1 / FS)), 3) for k in range(4)]))
    best.sort()
    print('  identity (s=+1, off 0):', [b for b in best if b[1] == 1 and b[2] == 0][0])
    for b in best[:4]:
        print(f'  best fit: s {b[1]:+d} off {b[2]:3d}: median err {b[0]*1e6:.1f} us, within-1 per diameter {b[3]}')
    e913 = np.array([abs(r['tau']['9-13'] - r['geo']['9-13']) for r in rows])
    bad = e913 >= 1 / FS
    spk = np.array([r['stem'].split('_')[0] if '_' in r['stem'] else r['stem'][:6] for r in rows])
    az = np.array([r['az'] for r in rows]); el = np.array([r['el'] for r in rows]); di = np.array([r['dist'] for r in rows])
    print(f'  9-13 fail {bad.mean():.3f}; az fail/ok median {np.median(az[bad]) if bad.any() else None} / {np.median(az[~bad])}; '
          f'|cos az| fail/ok {np.median(np.abs(np.cos(np.radians(az[bad])))) if bad.any() else None:.2f} / {np.median(np.abs(np.cos(np.radians(az[~bad])))):.2f}; '
          f'el fail/ok {np.median(el[bad]) if bad.any() else None} / {np.median(el[~bad])}; dist fail/ok {np.median(di[bad]) if bad.any() else None} / {np.median(di[~bad])}')
    # by 10-deg azimuth bin
    hb = {}
    for a, b in zip(np.round(az / 10) * 10, bad):
        hb.setdefault(int(a), [0, 0]); hb[int(a)][0] += 1; hb[int(a)][1] += int(b)
    print('  az bin: n / fail ->', {k: f'{v[0]}/{v[1]}' for k, v in sorted(hb.items()) if v[1]})
    # by stem prefix (speaker / session) and by az-position
    ps = {}
    for st, b in zip([r['stem'] for r in rows], bad):
        k = '_'.join(st.split('_')[:2])
        ps.setdefault(k, [0, 0]); ps[k][0] += 1; ps[k][1] += int(b)
    worst = sorted(ps.items(), key=lambda kv: -kv[1][1])[:8]
    print('  stem prefix (n/fail), worst 8:', worst, '; prefixes with any fail', sum(1 for v in ps.values() if v[1]), 'of', len(ps))
    print('  example stems:', [r['stem'] for r, b in zip(rows, bad) if b][:3], [r['stem'] for r, b in zip(rows, bad) if not b][:2])
