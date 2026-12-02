"""
	HuBERT iteration-2 targets for spec_objective_pretrain.py --objective hubert --k 500 (Yotam 2026-12-02, RQ3 arm C2-it2).
	Features: C2 seed 1's spectral encoder (exp/joint_pretrain/specobj_c2/spec_encoder_final.pth), FIXED layer 12 of 24
	(chosen a priori, no downstream labels): the residual stream after layer 12 (hidden + residual, as the next layer
	receives it), unmasked input, eval mode; the 8 frequency-row tokens of each time column averaged -> one 768-dim
	vector per column (26 per clip; a column = 16 frames = 160 ms, the encoder's time resolution). No normalisation
	(as fairseq's dump_hubert_feature).
	k-means: sklearn MiniBatchKMeans with it1's settings except n_clusters = 500 (HuBERT it2 default), fit on the columns
	of a seeded random 10 % of the training clips (5,000 clips x 26 = 130,000 vectors); preval is never used for the fit.
	Labels: each column's ID repeated over its 16 frames -> int16 (N, 416), frames 409..415 = -1 (as it1), so the
	trainer's head / loss / masking are unchanged.
	Outputs in --out-dir: kmeans.pkl, kmeans_labels_{pretrain,preval}.npy, info.json (fit size, inertia, cluster
	usage: used clusters, max share, usage entropy (nats, bits) and perplexity per split).
"""
import argparse, json, os, pickle, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage2_pretrain as s2  # noqa: E402
from spec_objective_pretrain import SpecObjective, embed_full, ROWS, COLS  # noqa: E402
from ssamba_spatial_pretrain import TarMicSigDataset  # noqa: E402


@torch.no_grad()
def column_feats(model, sig, layer):
	enc = model.spec
	X = model.spec_input(sig)
	x = enc.v.pos_drop(embed_full(enc, X))
	h, r = x, None
	for lyr in enc.v.layers[:layer]:
		h, r = lyr(h, r)
	f = (h + r).float()[:, 1:]  # (B, 208, D) residual stream after `layer` layers, CLS dropped
	return f.view(f.shape[0], ROWS, COLS, -1).mean(1)  # (B, 26, D)


def usage(lab, k):
	cnt = np.bincount(lab.astype(np.int64), minlength=k)
	p = cnt / cnt.sum()
	H = float(-(p[p > 0] * np.log(p[p > 0])).sum())
	return {'used_clusters': int((cnt > 0).sum()), 'max_share': float(p.max()), 'entropy_nats': H,
			'entropy_bits': H / np.log(2), 'entropy_frac_of_max': H / np.log(k), 'usage_perplexity': float(np.exp(H))}


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--tar', required=True)
	ap.add_argument('--ckpt', required=True)
	ap.add_argument('--out-dir', required=True)
	ap.add_argument('--layer', type=int, default=12)
	ap.add_argument('--k', type=int, default=500)
	ap.add_argument('--num-train', type=int, default=50000)
	ap.add_argument('--fit-frac', type=float, default=0.1)
	ap.add_argument('--seed', type=int, default=1)
	ap.add_argument('--bs', type=int, default=64)
	ap.add_argument('--num-workers', type=int, default=5)
	args = ap.parse_args()
	os.makedirs(args.out_dir, exist_ok=True)
	dev = 'cuda'
	ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
	model = SpecObjective('hubert', use_checkpointing=False)
	model.spec.load_state_dict(ck['state_dict'])
	model.spec_mean.fill_(ck['meta']['in_mean']); model.spec_std.fill_(ck['meta']['in_std'])
	model = model.to(dev).eval()
	v = model.spec.v
	assert not getattr(v, 'if_bidirectional', False) and len(v.layers) == 24 and 1 <= args.layer < 24, (len(v.layers),)
	print(f'[model] {args.ckpt}: layer {args.layer} of {len(v.layers)}, in_mean {ck["meta"]["in_mean"]:.4f} in_std {ck["meta"]["in_std"]:.4f}', flush=True)
	tr = TarMicSigDataset(args.tar, 'pretrain', args.num_train)
	va = TarMicSigDataset(args.tar, 'preval', None)

	def feats(ds, idx):
		loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx), batch_size=args.bs, shuffle=False,
											 num_workers=args.num_workers)
		out = []
		for i, sig in enumerate(loader):
			out.append(column_feats(model, sig.to(dev).float(), args.layer).cpu().numpy())
			if i % 100 == 0:
				print(f'  {i * args.bs} / {len(idx)} ({time.time() - t0:.0f} s)', flush=True)
		return np.concatenate(out)  # (n, 26, D)

	t0 = time.time()
	rng = np.random.default_rng(args.seed)
	fit_idx = sorted(rng.choice(len(tr), int(round(args.fit_frac * len(tr))), replace=False).tolist())
	X = feats(tr, fit_idx).reshape(-1, 768)
	assert np.isfinite(X).all()
	print(f'[fit] {len(fit_idx)} clips, {X.shape[0]} column vectors x {X.shape[1]} dims ({time.time() - t0:.0f} s)', flush=True)
	from sklearn.cluster import MiniBatchKMeans
	km = MiniBatchKMeans(n_clusters=args.k, init='k-means++', max_iter=100, batch_size=10000, tol=0.0,
						 max_no_improvement=100, n_init=20, reassignment_ratio=0.0, random_state=args.seed, verbose=0)
	km.fit(X)
	inertia = float(-km.score(X) / X.shape[0])
	print(f'[fit] k-means done ({time.time() - t0:.0f} s), mean squared distance per vector {inertia:.2f}', flush=True)
	with open(os.path.join(args.out_dir, 'kmeans.pkl'), 'wb') as f:
		pickle.dump(km, f)
	info = {'ckpt': args.ckpt, 'layer': args.layer, 'k': args.k, 'fit_clips': len(fit_idx), 'fit_vectors': int(X.shape[0]),
			'inertia_per_vector': inertia, 'fit_usage': usage(km.predict(X), args.k), 'args': vars(args)}
	del X
	for name, ds in (('pretrain', tr), ('preval', va)):
		F_ = feats(ds, list(range(len(ds))))
		col = km.predict(F_.reshape(-1, 768).astype(np.float32)).reshape(len(ds), COLS)
		lab = np.repeat(col, 16, axis=1).astype(np.int16)  # (N, 416)
		lab[:, s2.FB_FRAMES:] = -1
		np.save(os.path.join(args.out_dir, f'kmeans_labels_{name}.npy'), lab)
		info[name] = {'clips': len(ds), 'columns': usage(col.reshape(-1), args.k)}
		print(f'[{name}] done: {info[name]}', flush=True)
	with open(os.path.join(args.out_dir, 'info.json'), 'w') as f:
		json.dump(info, f, indent=1)
	print(f'[done] {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
	main()
