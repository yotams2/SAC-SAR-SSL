""" Divergence diagnostic (Yotam 12-12; DIAGNOSTIC ONLY): replay the batch that fired the loss guard.

usage: replay_guard.py EXP_DIR OUT_JSON [NOISE_FREE_JSON]
 1. Rebuild each step's batch from the trainer's order (perm seed = seed*1000 + epoch) and check it equals GUARD_FIRED.json's.
 2. Forward (train mode, no grad) the guard batch and the 14 batches before it with
      W_spike = guard_state.pth (the weights that produced the spike)  and  W_4400 = latest.pth (an earlier, full checkpoint),
    K = 4 mask draws each; per-clip MPC NCE (self-contained per clip: the negatives are that clip's other masked patches).
 3. Per-clip input statistics for those batches vs 1,024 random training clips (reference percentiles).
"""
import json
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ssamba_spatial_pretrain as T  # noqa: E402
import diag_hooks  # noqa: E402

E, OUT = sys.argv[1], sys.argv[2]
NF = json.load(open(sys.argv[3])) if len(sys.argv) > 3 and os.path.exists(sys.argv[3]) else None
A = json.load(open(os.path.join(E, 'args.json')))
G = json.load(open(os.path.join(E, 'GUARD_FIRED.json')))
dev = 'cuda'
ds = T.TarMicSigDataset(A['tar'], 'pretrain', A['num_train'])
spe = len(ds) // A['bs']
gstep = G['step']


def batch_ids(step):
	ep, b = step // spe, step % spe
	perm = torch.randperm(len(ds), generator=torch.Generator().manual_seed(A['seed'] * 1000 + ep))
	return perm[b * A['bs']:(b + 1) * A['bs']].tolist()


res = {'guard_step': gstep, 'order_check': batch_ids(gstep) == G['batch']}
print('[order] rebuilt batch == GUARD_FIRED batch:', res['order_check'], flush=True)
steps = list(range(gstep - 14, gstep + 1))

stft_mod = T.at_module.STFT(win_len=T.WIN_LEN, win_shift_ratio=T.WIN_SHIFT_RATIO, nfft=T.NFFT).to(dev)
model = T.SSAMBASpatialPretrain(A['mask_patch'], A['recon_lambda'], A['classif_lambda'], A['sac_lambda'], A['sac_sigma'],
								A['sac_temp'], input_mode=A['input']).to(dev)
diag_hooks.install(model)


def load(path):
	st = torch.load(path, map_location='cpu', weights_only=False)
	model.load_state_dict(st['model'])
	return int(st['step'])


def sig_of(ids):
	return torch.from_numpy(np.stack([ds[i] for i in ids]).astype(np.float32))


def clip_stats(sig, X):
	""" sig (nb, ns, 2) float in [-1, 1); X (nb, 4, 256, 256) normalised input """
	s = sig.numpy().astype(np.float64)
	rms = np.sqrt((s ** 2).mean(1)) + 1e-12
	fr = s[:, :s.shape[1] // 512 * 512].reshape(s.shape[0], -1, 512, 2)
	frms = np.sqrt((fr ** 2).mean(2)) + 1e-12
	pat = model.encoder.unfold(X).transpose(1, 2)  # (nb, 256, 1024)
	return {
		'rms_db_ch0': 20 * np.log10(rms[:, 0]), 'rms_db_ch1': 20 * np.log10(rms[:, 1]),
		'ild_db': 20 * np.log10(rms[:, 1] / rms[:, 0]),
		'peak': np.abs(s).max((1, 2)),
		'clip_frac': (np.abs(s) >= 32766 / 32768).mean((1, 2)),
		'silent_frac': (20 * np.log10(frms) < -60).mean((1, 2)),
		**{f'xabs_max_c{c}': X[:, c].abs().amax((1, 2)).cpu().numpy() for c in range(X.shape[1])},
		'patch_norm_max': pat.norm(dim=-1).amax(1).cpu().numpy(),
		'patch_norm_mean': pat.norm(dim=-1).mean(1).cpu().numpy(),
	}


@torch.no_grad()
def run(ids, K=4, seed=0):
	sig = sig_of(ids)
	_, reim = T.stft_reim(stft_mod, sig.to(dev))
	X = (model.ipd(reim) - model.in_mean) / model.in_std
	per = []
	terms = []
	for k in range(K):
		random.seed(seed + k); torch.manual_seed(seed + k)
		out = model(reim)
		d = diag_hooks.take(model)
		terms.append({kk: float(v) for kk, v in out.items()})
		per.append(d)
	return sig, X, terms, per


@torch.no_grad()
def per_clip_nce(ids, K=4):
	""" per-clip MPC NCE: run each clip as its own batch row; the term is self-contained per clip """
	sig = sig_of(ids)
	_, reim = T.stft_reim(stft_mod, sig.to(dev))
	X = (model.ipd(reim) - model.in_mean) / model.in_std
	v = np.zeros((K, len(ids)))
	lmax = np.zeros((K, len(ids)))
	for k in range(K):
		random.seed(100 + k)
		for j in range(len(ids)):
			_, n1 = model.encoder.mpc(X[j:j + 1], mask_patch=model.mask_patch, cluster=True)
			dj = diag_hooks.take(model)
			v[k, j] = float(n1); lmax[k, j] = dj['mpc_logit_max']
	return sig, X, v, lmax


model.train()
ckpts = {'W_spike': os.path.join(E, 'guard_state.pth'), 'W_4400': os.path.join(E, 'latest.pth')}
for wn, path in ckpts.items():
	st = load(path)
	res[wn] = {'ckpt_step': st, 'batches': {}}
	for s in steps:
		_, _, terms, per = run(batch_ids(s))
		res[wn]['batches'][s] = {'mpc': [t['mpc'] for t in terms], 'mpg': [t['mpg'] for t in terms], 'loss': [t['loss'] for t in terms],
								 'logit_max': [p['mpc_logit_max'] for p in per], 'clip_max': [p['mpc_clip_max'] for p in per],
								 'clip_argmax_id': [batch_ids(s)[p['mpc_clip_argmax']] for p in per],
								 'tgt_norm_max': [p['mpc_tgt_norm_max'] for p in per], 'pred_norm_max': [p['mpc_pred_norm_max'] for p in per],
								 'enc_out_norm_max': [p['enc_out_norm_max'] for p in per]}
		b = res[wn]['batches'][s]
		print(f"[{wn} @{st}] batch of step {s}: mpc {np.mean(b['mpc']):.3f} (draws {np.round(b['mpc'], 2).tolist()}) clip_max {np.max(b['clip_max']):.1f} "
			  f"id {b['clip_argmax_id']} logit_max {np.max(b['logit_max']):.1f} tgt_norm_max {np.max(b['tgt_norm_max']):.1f} pred_norm_max {np.max(b['pred_norm_max']):.1f}", flush=True)
	# per-clip NCE on the guard batch
	sig, X, v, lmax = per_clip_nce(G['batch'])
	m = v.mean(0)
	order = np.argsort(-m)
	res[wn]['guard_batch_per_clip'] = {'ids': [G['batch'][j] for j in order[:10]], 'nce_mean': m[order[:10]].tolist(),
									   'nce_median_all': float(np.median(m)), 'share_of_sum_top1': float(m[order[0]] / m.sum()),
									   'share_top3': float(m[order[:3]].sum() / m.sum()), 'logit_max_top': lmax.mean(0)[order[:10]].tolist()}
	print(f"[{wn}] guard batch per-clip NCE: median {np.median(m):.3f}; top10 {[(G['batch'][j], round(float(m[j]), 2)) for j in order[:10]]}; "
		  f"top1 share {m[order[0]] / m.sum():.2%}, top3 {m[order[:3]].sum() / m.sum():.2%}", flush=True)

# input statistics: window batches vs a random reference
load(ckpts['W_4400'])
rng = np.random.default_rng(0)
ref_ids = sorted(rng.choice(len(ds), 1024, replace=False).tolist())


@torch.no_grad()
def stats_of(ids):
	out = {}
	for j0 in range(0, len(ids), 128):
		sig = sig_of(ids[j0:j0 + 128])
		_, reim = T.stft_reim(stft_mod, sig.to(dev))
		X = (model.ipd(reim) - model.in_mean) / model.in_std
		for k, v in clip_stats(sig, X).items():
			out.setdefault(k, []).extend(np.asarray(v).tolist())
	return {k: np.array(v) for k, v in out.items()}


R = stats_of(ref_ids)
res['reference_percentiles'] = {k: {p: float(np.percentile(v, p)) for p in (0.1, 1, 50, 99, 99.9)} for k, v in R.items()}
win_ids = [i for s in steps for i in batch_ids(s)]
W = stats_of(win_ids)
top = res['W_spike']['guard_batch_per_clip']['ids'][:5]
meta = [json.loads(l) for l in open(A['tar'] + '.meta.jsonl')]
meta = {r['i']: r for r in meta if r['split'] == 'pretrain'}
nf = {z['i'] for z in NF['zero_power'] if z['split'] == 'pretrain'} if NF else None
res['noise_free_in_window'] = sorted(nf & set(win_ids)) if nf is not None else 'noise_free.json missing'
res['noise_free_in_guard_batch'] = sorted(nf & set(G['batch'])) if nf is not None else 'noise_free.json missing'
flag = {}
for k, v in W.items():
	lo, hi = np.percentile(R[k], 0.1), np.percentile(R[k], 99.9)
	flag[k] = {'n_window_beyond_ref_0.1_99.9': int(((v < lo) | (v > hi)).sum()), 'window_min': float(v.min()), 'window_max': float(v.max())}
res['window_vs_reference'] = flag
gpos = {i: j for j, i in enumerate(win_ids)}
res['top_clips'] = []
for i in top:
	j = gpos[i]
	res['top_clips'].append({'id': i, **{k: float(W[k][j]) for k in W}, 'meta': meta.get(i),
							 'percentile_vs_ref': {k: float((R[k] < W[k][j]).mean() * 100) for k in W},
							 'noise_free': (i in nf) if nf is not None else None})
for c in res['top_clips']:
	print('[top clip]', json.dumps(c)[:900], flush=True)
print('[window vs reference]', json.dumps(flag), flush=True)
print('[noise-free] in window', res['noise_free_in_window'], 'in guard batch', res['noise_free_in_guard_batch'], flush=True)
json.dump(res, open(OUT, 'w'), indent=1, default=float)
print('[done]', OUT)
