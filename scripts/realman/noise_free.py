""" Divergence diagnostic (12-12): which RealMAN pretrain clips got zero-power noise (render stats: zero_power 12).
Recomputes each clip's noise segment power from the staged noise tars + render meta. CPU.
usage: noise_free.py META_JSONL NOISE_DIR OUT_JSON """
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render_pretrain import read_tar, NS
meta = [json.loads(l) for l in open(sys.argv[1])]
by = {}
for r in meta:
    by.setdefault(r['noise_scene'], []).append(r)
pv, zero = {}, []
for sc, rows in sorted(by.items()):
    wavs, _ = read_tar(os.path.join(sys.argv[2], sc + '.tar'))
    for r in rows:
        v = wavs[r['noise']][r['noise_start']:r['noise_start'] + NS].astype(np.float64) / 32768.0
        p = float(np.mean(v ** 2))
        pv[f"{r['split']}/{r['i']}"] = p
        if p <= 0:
            zero.append(dict(split=r['split'], i=r['i'], scene=r['scene'], noise_scene=sc, noise=r['noise'], noise_start=r['noise_start']))
    print(sc, len(rows), 'zero so far', len(zero), flush=True)
    del wavs
json.dump(dict(n=len(pv), zero_power=zero, noise_db={k: (10 * np.log10(v) if v > 0 else None) for k, v in pv.items()}), open(sys.argv[3], 'w'))
print('zero-power noise clips:', len(zero), [(z['split'], z['i']) for z in zero])
