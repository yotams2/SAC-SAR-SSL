""" Divergence diagnostic (12-12): summarise exp/_diag_div/<arm>/diag.jsonl (+ grad_norm.jsonl); stdlib only (runs on the Jupyter node).
Per metric: mean / max over 100-step bins, slope (least squares per 100 steps), max over the run.
Also: the resumed nosac trajectory vs the original run's 20-step log over 4,400-4,534 (reproduction check).
usage: diag_summary.py DIAG_ROOT ORIG_NOSAC_EXP OUT_JSON """
import json, math, os, statistics as st, sys
R, ORIG, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
KEYS = ['loss', 'mpc', 'mpg', 'acc', 'mpc_logit_max', 'mpc_logit_min', 'mpc_logit_std', 'mpc_pos_mean', 'mpc_neg_mean', 'mpc_clip_max',
        'mpc_tgt_norm_mean', 'mpc_tgt_norm_max', 'mpc_pred_norm_mean', 'mpc_pred_norm_max', 'enc_out_norm_mean', 'enc_out_norm_max',
        'L0_h_absmax_mpc', 'L0_res_absmax_mpc', 'L12_h_absmax_mpc', 'L12_res_absmax_mpc', 'L23_h_absmax_mpc', 'L23_res_absmax_mpc',
        'L0_h_absmax_other', 'L12_h_absmax_other', 'L23_h_absmax_other', 'L23_res_absmax_other', 'gn']


def slope(xs, ys):
    mx, my = st.mean(xs), st.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0.0


res = {}
for arm in ('nosac_rm', 'sac_rm'):
    d = os.path.join(R, arm)
    f = os.path.join(d, 'diag.jsonl')
    if not os.path.exists(f):
        res[arm] = 'missing'; continue
    rows = {}
    for l in open(f):
        r = json.loads(l); rows[r['step']] = r  # last write wins (none expected twice)
    gnp = os.path.join(d, 'grad_norm.jsonl')
    if os.path.exists(gnp):
        for l in open(gnp):
            g = json.loads(l)
            if g['step'] in rows:
                rows[g['step']]['gn'] = g['gn']; rows[g['step']]['clipped'] = g['clipped']
    steps = sorted(rows)
    s0 = steps[0]
    out = {'steps': [steps[0], steps[-1]], 'n': len(steps), 'dtype': rows[s0].get('dtype'), 'amp': rows[s0].get('amp'),
           'n_clipped': sum(1 for s in steps if rows[s].get('clipped')), 'nonfinite_rows': 0, 'metrics': {}}
    for k in KEYS:
        xs = [s for s in steps if k in rows[s] and isinstance(rows[s][k], (int, float))]
        if not xs:
            continue
        ys = [float(rows[s][k]) for s in xs]
        out['nonfinite_rows'] += sum(1 for y in ys if not math.isfinite(y))
        bins = {}
        for s, y in zip(xs, ys):
            bins.setdefault((s - s0) // 100, []).append(y)
        out['metrics'][k] = {'first100_mean': st.mean(bins[0]), 'last100_mean': st.mean(bins[max(bins)]),
                             'bin_means': [round(st.mean(v), 4) for _, v in sorted(bins.items())],
                             'bin_max': [round(max(v), 4) for _, v in sorted(bins.items())],
                             'max': max(ys), 'max_step': xs[ys.index(max(ys))],
                             'slope_per_100': 100 * slope(xs, ys), 'cv': st.pstdev(ys) / abs(st.mean(ys)) if st.mean(ys) else None}
    res[arm] = out
    print(f'== {arm}: steps {out["steps"]} ({out["n"]} rows), dtype {out["dtype"]}, amp {out["amp"]}, clipped {out["n_clipped"]}, non-finite {out["nonfinite_rows"]}')
    for k, m in out['metrics'].items():
        print(f'  {k:22s} first100 {m["first100_mean"]:9.3f} last100 {m["last100_mean"]:9.3f} slope/100 {m["slope_per_100"]:+8.3f} '
              f'max {m["max"]:9.3f} @ {m["max_step"]}  bins {m["bin_means"]}')
# reproduction check: original 20-step log vs resumed rows over 4,400-4,534
orig = [json.loads(l) for l in open(os.path.join(ORIG, 'log.jsonl'))]
orig = {r['step']: r for r in orig if 'mpc' in r and 4400 < r['step'] <= 4540}
nos = res.get('nosac_rm')
if isinstance(nos, dict):
    rows = {json.loads(l)['step']: json.loads(l) for l in open(os.path.join(R, 'nosac_rm', 'diag.jsonl'))}
    cmp = []
    for s, o in sorted(orig.items()):
        win = [rows[t]['mpc'] for t in range(s - 20, s) if t in rows]
        winl = [rows[t]['loss'] for t in range(s - 20, s) if t in rows]
        if len(win) == 20:
            cmp.append({'step': s, 'orig_mpc': o['mpc'], 'resumed_mpc': st.mean(win), 'orig_loss': o['loss'], 'resumed_loss': st.mean(winl)})
    res['reproduction_4400_4540'] = cmp
    print('== reproduction (20-step means: original vs resumed)')
    for c in cmp:
        print(f"  step {c['step']}: mpc {c['orig_mpc']:.4f} vs {c['resumed_mpc']:.4f}   loss {c['orig_loss']:.4f} vs {c['resumed_loss']:.4f}")
    r4534 = rows.get(4534)
    if r4534:
        print('  resumed step 4534:', {k: r4534[k] for k in ('loss', 'mpc', 'mpg', 'mpc_logit_max', 'mpc_pred_norm_max') if k in r4534})
        res['resumed_4534'] = r4534
json.dump(res, open(OUT, 'w'), indent=1)
