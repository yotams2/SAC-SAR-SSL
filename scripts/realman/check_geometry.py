"""RealMAN pilot Step 0b (decisions 2026-12-09 08:08): aggregate stage_scene.py check rows (<OUT>/check/*.jsonl).
Per scene (all splits pooled, and per split): fraction of static clips whose GCC-PHAT TDOA is within one 16-kHz sample
(62.5 us) of the geometric TDOA, for the four 12-cm diameters 9-13, 10-14, 11-15, 12-16. FAIL rule: 9-13 < 90 % in any
scene. To explain 11-15: fit each ring-2 mic's angle theta_m (r = 6 cm) from the centre pairs (0, m), all clips pooled,
grid 0..359 deg, minimising the median |tau - geo|; nominal theta_m = 45 (m - 9) deg.
usage: python check_geometry.py CHECK_DIR OUT_JSON"""
import glob, json, math, os, sys
import numpy as np
C, FS, R2 = 343.0, 16000, 0.06
DIAM = ['9-13', '10-14', '11-15', '12-16']


def src(r):
    az, el = math.radians(r['az']), math.radians(r['el'])
    return np.array([r['dist'] * math.cos(el) * math.cos(az), r['dist'] * math.cos(el) * math.sin(az), r['dist'] * math.sin(el)])


def main(cdir, out):
    rows = []
    for fn in sorted(glob.glob(os.path.join(cdir, '*.jsonl'))):
        split, scene = os.path.basename(fn)[:-6].split('_', 1)
        for l in open(fn):
            r = json.loads(l); r['split'], r['scene'] = split, scene; rows.append(r)
    res = dict(n_clips=len(rows), per_scene={}, per_scene_split={}, fail_9_13=[])
    groups = {}
    for r in rows:
        groups.setdefault(('scene', r['scene']), []).append(r)
        groups.setdefault(('split', f"{r['split']}_{r['scene']}"), []).append(r)
    for (kind, key), g in sorted(groups.items()):
        d = {'n': len(g)}
        for p in DIAM:
            e = np.array([abs(r['tau'][p] - r['geo'][p]) for r in g])
            d[p] = round(float(np.mean(e < 1 / FS)), 4)
            d[p + '_med_us'] = round(float(np.median(e)) * 1e6, 1)
        res['per_scene' if kind == 'scene' else 'per_scene_split'][key] = d
        if kind == 'scene' and d['9-13'] < 0.90:
            res['fail_9_13'].append(key)
    # ring-2 angle fit from centre pairs (0, m)
    S = np.stack([src(r) for r in rows]) if rows else np.zeros((0, 3))
    fit = {}
    for m in range(9, 17):
        tau = np.array([r['tau'][f'0-{m}'] for r in rows])
        best = None
        for th in range(360):
            t = math.radians(th)
            pm = np.array([R2 * math.cos(t), R2 * math.sin(t), 0.0])
            geo = (np.linalg.norm(S - pm, axis=1) - np.linalg.norm(S, axis=1)) / C
            e = float(np.median(np.abs(tau - geo)))
            if best is None or e < best[0]:
                best = (e, th, float(np.mean(np.abs(tau - geo) < 1 / FS)))
        nominal = 45 * (m - 9)
        fit[m] = dict(fitted_deg=best[1], nominal_deg=nominal, dev_deg=((best[1] - nominal + 180) % 360) - 180,
                      median_err_us=round(best[0] * 1e6, 1), within1_at_fit=round(best[2], 4))
    res['ring2_angle_fit'] = fit
    json.dump(res, open(out, 'w'), indent=1)
    print(f"clips {len(rows)}; scenes {len(res['per_scene'])}; FAIL 9-13 (<90 %): {res['fail_9_13'] or 'none'}")
    print(f"{'scene':22s} {'n':>5s} " + ' '.join(f'{p:>7s}' for p in DIAM))
    for k, d in res['per_scene'].items():
        print(f"{k:22s} {d['n']:5d} " + ' '.join(f'{d[p]:7.3f}' for p in DIAM))
    for m, f in fit.items():
        print(f"mic {m}: fitted {f['fitted_deg']:3d} deg (nominal {f['nominal_deg']:3d}, dev {f['dev_deg']:+4d}); median err {f['median_err_us']} us; within-1 {f['within1_at_fit']}")


if __name__ == '__main__':
    main(*sys.argv[1:3])
