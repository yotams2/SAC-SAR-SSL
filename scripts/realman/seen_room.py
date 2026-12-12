""" REPORT-ONLY (Yotam 12-12): seen-room advantage of the frozen TDOA probe.
seen   = probe 'val' split = official VAL-split utterances of the TRAINING scenes (scenes shared with train, speakers disjoint)
unseen = probe 'test' split = official TEST-split utterances of the 7 held-out scenes (our rules' test set)
Ridge on standardised embeddings; alpha by 5-fold speaker-grouped CV on TRAIN only (val is not used for selection here, unlike
probe_ci.py), refit on all train. Scene bootstrap (4,000 draws, seed 0) per set and for the gap ratio unseen / seen (independent draws).
usage: seen_room.py PROBE_TAR EMB_DIR OUT_JSON """
import glob, json, os, sys
import numpy as np
from probe_tdoa import ALPHAS, ridge_fit
tar, emb, out = sys.argv[1:4]
M = {}
for l in open(tar + '.meta.jsonl'):
    if l.strip():
        m = json.loads(l); M[(m['split'], m['i'])] = m
FOCUS = ['ipd16_sac_2x', 'ipd16_nosac_2x', 'pinnanet']
rng = np.random.default_rng(0)
R = {'models': {}}
first = True
for p in sorted(glob.glob(f'{emb}/*.npz')):
    n = os.path.basename(p)[:-4]
    if n.endswith('_smoke'):
        continue
    Z = np.load(p)
    meta = {s: [M[(s, int(i))] for i in Z[f'ids_{s}']] for s in ('train', 'val', 'test')}
    y = {s: np.array([m['tdoa_s'] * 1e6 for m in meta[s]]) for s in meta}
    sc = {s: np.array([m['scene'] for m in meta[s]]) for s in meta}
    spk = np.array([m['speaker'] for m in meta['train']])
    if first:
        tr_sc, va_sc, te_sc = set(sc['train']), set(sc['val']), set(sc['test'])
        sp_va = {m['speaker'] for m in meta['val']}; sp_te = {m['speaker'] for m in meta['test']}
        R['sets'] = dict(n=dict(train=len(y['train']), val=len(y['val']), test=len(y['test'])), val_scenes=sorted(va_sc), test_scenes=sorted(te_sc),
                         val_scenes_in_train=sorted(va_sc & tr_sc), test_scenes_in_train=sorted(te_sc & tr_sc),
                         speakers_val_in_train=len(sp_va & set(spk)), speakers_test_in_train=len(sp_te & set(spk)),
                         label_abs_mean={s: float(np.abs(y[s]).mean()) for s in y}, label_std={s: float(y[s].std()) for s in y})
        print('[sets]', json.dumps(R['sets']))
        us = np.unique(spk); perm = rng.permutation(len(us)); fold_of = {us[j]: k % 5 for k, j in enumerate(perm)}
        folds = np.array([fold_of[s] for s in spk])
        first = False
    X0 = Z['Z_train'].astype(np.float64); mu, sd = X0.mean(0), X0.std(0) + 1e-8
    f = lambda z: (z.astype(np.float64) - mu) / sd
    X, Xv, Xt = f(X0), f(Z['Z_val']), f(Z['Z_test'])
    cv = []
    for a in ALPHAS:
        e = []
        for k in range(5):
            tr, ho = folds != k, folds == k
            ym = y['train'][tr].mean(); w = ridge_fit(X[tr], y['train'][tr] - ym, a)
            e.append(np.abs(X[ho] @ w + ym - y['train'][ho]))
        cv.append(np.concatenate(e).mean())
    a = ALPHAS[int(np.argmin(cv))]
    ym = y['train'].mean(); w = ridge_fit(X, y['train'] - ym, a)
    err = {'val': np.abs(Xv @ w + ym - y['val']), 'test': np.abs(Xt @ w + ym - y['test'])}
    base = {s: np.abs(ym - y[s]) for s in ('val', 'test')}
    def boot(e, s):
        S = sorted(set(sc[s])); ix = np.array([S.index(c) for c in sc[s]])
        t, c = np.bincount(ix, e, minlength=len(S)), np.bincount(ix, minlength=len(S)).astype(float)
        B = np.random.default_rng(1 if s == 'val' else 2).integers(0, len(S), (4000, len(S)))
        return t[B].sum(1) / c[B].sum(1)
    bv, bt = boot(err['val'], 'val'), boot(err['test'], 'test')
    r = dict(alpha=float(a), cv_mae_train=float(min(cv)),
             seen_mae=float(err['val'].mean()), seen_ci95=np.percentile(bv, [2.5, 97.5]).tolist(),
             unseen_mae=float(err['test'].mean()), unseen_ci95=np.percentile(bt, [2.5, 97.5]).tolist(),
             gap_ratio=float(err['test'].mean() / err['val'].mean()), gap_ratio_ci95=np.percentile(bt / bv, [2.5, 97.5]).tolist(),
             gap_us=float(err['test'].mean() - err['val'].mean()),
             seen_over_mean_baseline=float(err['val'].mean() / base['val'].mean()), unseen_over_mean_baseline=float(err['test'].mean() / base['test'].mean()),
             seen_per_scene={c: float(err['val'][sc['val'] == c].mean()) for c in sorted(set(sc['val']))})
    R['models'][n] = r
    R['mean_baseline'] = {s: float(base[s].mean()) for s in base}
    print(f"{'*' if n in FOCUS else ' '} {n:24s} alpha {a:g}  seen {r['seen_mae']:7.2f} [{r['seen_ci95'][0]:.1f}, {r['seen_ci95'][1]:.1f}]  unseen {r['unseen_mae']:7.2f} [{r['unseen_ci95'][0]:.1f}, {r['unseen_ci95'][1]:.1f}]  "
          f"gap x{r['gap_ratio']:.2f} [{r['gap_ratio_ci95'][0]:.2f}, {r['gap_ratio_ci95'][1]:.2f}] (+{r['gap_us']:.1f} us)  /mean seen {r['seen_over_mean_baseline']:.3f} unseen {r['unseen_over_mean_baseline']:.3f}", flush=True)
print('[mean baseline]', R['mean_baseline'])
json.dump(R, open(out, 'w'), indent=1)
