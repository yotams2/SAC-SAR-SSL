""" Divergence diagnostic (12-12): were any zero-noise clips in the batches before each no-SAC spike? (same seed -> same order)
usage: noise_window.py ARGS_JSON NOISE_FREE_JSON """
import json, sys
import torch
A = json.load(open(sys.argv[1])); NF = json.load(open(sys.argv[2]))
nf = {z['i'] for z in NF['zero_power'] if z['split'] == 'pretrain'}
n, bs = A['num_train'], A['bs']; spe = n // bs
def ids(step):
    ep, b = step // spe, step % spe
    p = torch.randperm(n, generator=torch.Generator().manual_seed(A['seed'] * 1000 + ep))
    return p[b * bs:(b + 1) * bs].tolist()
print('noise-free pretrain ids', sorted(nf))
for name, spike in [('nosac_rm (collapse ~6,400)', 6400), ('nosac_rm_r2', 4445), ('nosac_rm_clip', 4534)]:
    hits = [(s, sorted(set(ids(s)) & nf)) for s in range(spike - 200, spike + 1)]
    hits = [h for h in hits if h[1]]
    print(f'{name}: steps {spike - 200}-{spike}: batches with a noise-free clip: {hits}')
# every noise-free clip appears once per epoch: where (step within epoch 11) does each fall?
ep = 4534 // spe
p = torch.randperm(n, generator=torch.Generator().manual_seed(A['seed'] * 1000 + ep)).tolist()
pos = {c: ep * spe + p.index(c) // bs for c in nf}
print('epoch', ep, 'step of each noise-free clip:', dict(sorted(pos.items(), key=lambda kv: kv[1])))
