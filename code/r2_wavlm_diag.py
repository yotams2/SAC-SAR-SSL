"""
	Yotam 2026-12-02 13:55 §2: scale-invariant linear predictability of WavLM L13 from a spatial encoder (eval only).
	Segment level (as rs2seg): encoder = 16 time columns (mean over the frequency rows of the unmasked tokens), within-clip
	centred; WavLM = L13 pooled on the same columns (wavlm_seg_pool.py), within-clip centred, each dim / its train std
	(over all 50,000 training clips, ssamba_spatial_pretrain.seg_target_std). Clip level: clip-mean-pooled encoder
	(centred by the train-subsample mean) vs clip-pooled L13 standardised with the full-train mean / std.
	Ridge encoder -> WavLM, no intercept (everything centred), α = c · tr(XᵀX) / d (scale-invariant); c chosen by 5-fold
	CV grouped by clip on a seeded train subsample only (criterion: uniform R²); refit on the whole subsample; held-out R²
	on preval (all 4,000 clips): uniform mean over WavLM dims (primary), and weighted by each dim's raw train variance
	(secondary). Next to it, the debiased linear CKA as the penalties define it (seg: centred raw L13 columns; clip: raw
	clip-pooled L5 and L13). Output: one json line per checkpoint in --out.
	Usage: r2_wavlm_diag.py --out x.jsonl --ckpt label=encoder.pth [--ckpt label=random:<stats encoder.pth>] ...
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common.utils_module as at_module  # noqa: E402
import ssamba_spatial  # noqa: E402
from ssamba_spatial_pretrain import (TarMicSigDataset, IndexedDataset, SSAMBASpatialPretrain, encode_feats, seg_target_std,  # noqa: E402
									 debiased_cka_feat, r2_scores, WIN_LEN, WIN_SHIFT_RATIO, NFFT)

C_GRID = [1e-4, 1e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0]


def load_model(path, dev):
	""" path = encoder_*.pth, or 'random:<encoder_*.pth>' = the same architecture untrained (torch seed 0) with that
		checkpoint's input channel statistics (the floor row, as pretrain_probe's 'random'). """
	rand = path.startswith('random:')
	ck = torch.load(path[7:] if rand else path, map_location='cpu', weights_only=False)
	if rand:
		torch.manual_seed(0)
	m = SSAMBASpatialPretrain(150, 10.0, 1.0, 0.0, 0.613, 0.15, use_checkpointing=False, input_mode=ck['meta']['input'])
	if not rand:
		sd = {k[len(ssamba_spatial.SPATIAL_PREFIX):]: v for k, v in ck['state_dict'].items() if k.startswith(ssamba_spatial.SPATIAL_PREFIX)}
		m.encoder.load_state_dict(sd, strict=True)
	m.in_mean.copy_(torch.tensor(ck['meta']['in_mean']).view_as(m.in_mean)); m.in_std.copy_(torch.tensor(ck['meta']['in_std']).view_as(m.in_std))
	if ck['meta'].get('erase') is not None:  # LEACE-erased checkpoint (leace_fit.py)
		ssamba_spatial.attach_eraser(m.encoder, ck['meta']['erase'])
	return m.to(dev).eval()


def cv_ridge(X, Y, groups, var_w, nfold=5, seed=0):
	""" X (n, d), Y (n, k) fp64; groups (n,) clip ids -> best c by grouped k-fold CV on uniform R², and the CV table. """
	ug = np.unique(groups)
	fold_of = dict(zip(np.random.default_rng(seed).permutation(ug), np.arange(len(ug)) % nfold))
	f = torch.as_tensor(np.array([fold_of[g] for g in groups]), device=X.device)
	G = [X[f == k].T @ X[f == k] for k in range(nfold)]
	C = [X[f == k].T @ Y[f == k] for k in range(nfold)]
	Gs, Cs = sum(G), sum(C)
	tab = {c: [] for c in C_GRID}
	for k in range(nfold):
		Gt, Ct = Gs - G[k], Cs - C[k]
		e, V = torch.linalg.eigh(Gt)
		VtC = V.T @ Ct
		Xk, Yk = X[f == k], Y[f == k]
		for c in C_GRID:
			a = c * e.sum() / len(e)
			W = V @ (VtC / (e + a)[:, None])
			tab[c].append(r2_scores(Yk, Xk @ W, var_w)[0])
	cv = {c: float(np.mean(v)) for c, v in tab.items()}
	return max(cv, key=cv.get), cv


def fit_eval(Xt, Yt, Xv, Yv, groups, var_w):
	c, cv = cv_ridge(Xt, Yt, groups, var_w)
	G = Xt.T @ Xt
	W = torch.linalg.solve(G + c * torch.diagonal(G).sum() / G.shape[0] * torch.eye(G.shape[0], device=G.device, dtype=G.dtype), Xt.T @ Yt)
	u, w = r2_scores(Yv, Xv @ W, var_w)
	return {'r2_uniform': u, 'r2_varweighted': w, 'c': c, 'cv_uniform': {str(k): round(v, 4) for k, v in cv.items()}}


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--tar', default='/scratch200/yotams2/SAC-SAR-SSL/data/MicSig/simu_pretrain.tar')
	ap.add_argument('--targets', default='/scratch200/yotams2/SAC-SAR-SSL/exp/wavlm_targets')
	ap.add_argument('--ckpt', action='append', required=True, help='label=path')
	ap.add_argument('--out', required=True)
	ap.add_argument('--n-train', type=int, default=4000)
	ap.add_argument('--seed', type=int, default=7)
	ap.add_argument('--bs', type=int, default=64)
	ap.add_argument('--num-workers', type=int, default=5)
	args = ap.parse_args()
	dev = 'cuda'
	t0 = time.time()
	ds_tr, ds_va = TarMicSigDataset(args.tar, 'pretrain', 50000), TarMicSigDataset(args.tar, 'preval', None)
	tr_idx = sorted(np.random.default_rng(args.seed).choice(len(ds_tr), args.n_train, replace=False).tolist())
	mk = lambda ds, idx: torch.utils.data.DataLoader(torch.utils.data.Subset(IndexedDataset(ds), idx), batch_size=args.bs,
													 shuffle=False, num_workers=args.num_workers)
	ltr, lva = mk(ds_tr, tr_idx), mk(ds_va, list(range(len(ds_va))))
	# targets
	sd = torch.as_tensor(seg_target_std(args.targets, 13), device=dev).double()
	segf = {s: np.load(os.path.join(args.targets, f'wavlm_seg_{s}_L13.npy'), mmap_mode='r') for s in ('pretrain', 'preval')}
	clipf = {(s, L): np.load(os.path.join(args.targets, f'wavlm_{s}_L{L}.npy'), mmap_mode='r') for s in ('pretrain', 'preval') for L in (5, 13)}
	full13 = np.asarray(clipf[('pretrain', 13)]).astype(np.float64)
	cmu, csd = torch.as_tensor(full13.mean(0), device=dev), torch.as_tensor(full13.std(0), device=dev)
	del full13

	def seg_raw(s, I):
		y = torch.as_tensor(np.asarray(segf[s][I.numpy()]), device=dev).double()
		return y - y.mean(1, keepdim=True)

	stft = at_module.STFT(win_len=WIN_LEN, win_shift_ratio=WIN_SHIFT_RATIO, nfft=NFFT).to(dev)
	for spec in args.ckpt:
		label, path = spec.split('=', 1)
		m = load_model(path, dev)
		St, Et, It = encode_feats(m, stft, ltr, dev)
		Sv, Ev, Iv = encode_feats(m, stft, lva, dev)
		del m; torch.cuda.empty_cache()
		D = St.shape[-1]
		# segment level
		Yt_raw, Yv_raw = seg_raw('pretrain', It), seg_raw('preval', Iv)
		groups = np.repeat(It.numpy(), 16)
		seg = fit_eval(St.reshape(-1, D).double(), (Yt_raw / sd).reshape(-1, 768), Sv.reshape(-1, D).double(),
					   (Yv_raw / sd).reshape(-1, 768), groups, sd ** 2)
		seg['cka'] = float(debiased_cka_feat(Sv.reshape(-1, D), Yv_raw.reshape(-1, 768)))
		# clip level
		Ytc = (torch.as_tensor(np.asarray(clipf[('pretrain', 13)][It.numpy()]), device=dev).double() - cmu) / csd
		Yvc = (torch.as_tensor(np.asarray(clipf[('preval', 13)][Iv.numpy()]), device=dev).double() - cmu) / csd
		mu = Et.double().mean(0)
		clip = fit_eval(Et.double() - mu, Ytc, Ev.double() - mu, Yvc, It.numpy(), csd ** 2)
		for L in (5, 13):
			clip[f'cka_L{L}'] = float(debiased_cka_feat(Ev, torch.as_tensor(np.asarray(clipf[('preval', L)][Iv.numpy()]), device=dev).float()))
		rec = {'label': label, 'ckpt': path, 'n_train_clips': len(tr_idx), 'n_val_clips': int(len(Iv)), 'seg': seg, 'clip': clip,
			   'sec': round(time.time() - t0)}
		print(json.dumps(rec), flush=True)
		with open(args.out, 'a') as f:
			f.write(json.dumps(rec) + '\n')
	print(f'[done] {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
	main()
