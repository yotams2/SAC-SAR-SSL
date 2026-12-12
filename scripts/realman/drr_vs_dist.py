""" REPORT-ONLY (Yotam 12-12): DRR vs source distance WITHIN each scene (Spearman per scene; expected negative).
Clips: the RealMAN probe set (realman_probe.tar.meta.jsonl, all splits), DRR from drr_labels.json (channel 0, whole utterance).
Also without the exact-6.00 m distances (cap-like values) and per-scene sign test. stdlib only.
usage: drr_vs_dist.py PROBE_META DRR_LABELS OUT_JSON """
import json, math, sys, statistics as st
meta = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
drr = json.load(open(sys.argv[2]))
def ranks(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[o[j + 1]] == v[o[i]]:
            j += 1
        for k in range(i, j + 1):
            r[o[k]] = (i + j) / 2 + 1
        i = j + 1
    return r
def spearman(x, y):
    rx, ry = ranks(x), ranks(y)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry)); den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else float('nan')
by = {}
for m in meta:
    if m['stem'] in drr and m.get('dist') is not None and m['dist'] > 0:
        by.setdefault(m['scene'], []).append((m['dist'], drr[m['stem']], m['split']))
out = {}
print(f"{'scene':20s} {'split':10s} {'n':>5s} {'dist range m':>14s} {'rho':>7s} {'rho (no 6.00 m)':>16s} {'n 6.00':>6s}")
for sc, rows in sorted(by.items()):
    d = [r[0] for r in rows]; y = [r[1] for r in rows]
    keep = [i for i, v in enumerate(d) if abs(v - 6.0) > 1e-6]
    rho = spearman(d, y) if len(set(d)) > 2 else float('nan')
    rho2 = spearman([d[i] for i in keep], [y[i] for i in keep]) if len({d[i] for i in keep}) > 2 else float('nan')
    out[sc] = dict(n=len(rows), splits=sorted({r[2] for r in rows}), dist_min=min(d), dist_max=max(d), rho=rho, rho_no600=rho2, n_600=len(rows) - len(keep))
    print(f"{sc:20s} {'/'.join(out[sc]['splits']):10s} {len(rows):5d} {min(d):6.2f}-{max(d):5.2f} {rho:7.3f} {rho2:16.3f} {len(rows) - len(keep):6d}")
r = [v['rho'] for v in out.values() if not math.isnan(v['rho'])]
neg = sum(1 for v in r if v < 0)
# two-sided sign test vs 0.5
n = len(r); p = min(1.0, 2 * sum(math.comb(n, k) for k in range(0, min(neg, n - neg) + 1)) / 2 ** n)
pooled_w = sum(v['rho'] * v['n'] for v in out.values() if not math.isnan(v['rho'])) / sum(v['n'] for v in out.values() if not math.isnan(v['rho']))
summary = dict(n_scenes=n, n_negative=neg, sign_test_p=p, median_rho=st.median(r), clip_weighted_mean_rho=pooled_w,
               n_clips=sum(v['n'] for v in out.values()))
print('summary', json.dumps(summary))
json.dump(dict(per_scene=out, summary=summary), open(sys.argv[3], 'w'), indent=1)
