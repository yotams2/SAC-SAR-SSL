"""
	Post-hoc linear erasure of WavLM speech information from a FROZEN spatial encoder (Yotam 2026-12-02 16:00, §2).
	LEACE (Belrose et al. 2023), concept_erasure.LeaceEraser (package concept-erasure 0.2.4; defaults: affine, shrinkage,
	method 'leace'), vector-valued concept:
	  X = encoder segment features: the 16 time columns (256 ms) of the unmasked tokens, mean over the 16 frequency rows,
	      NOT within-clip centred (clip- and segment-level speech both covered), eval mode;
	  Z = WavLM Base+ on the same, time-aligned columns (wavlm_seg_pool.column_map; mid channel): top-32 PCs of L13 +
	      top-32 PCs of L5 (PCA on the fit clips' columns), 64 dims;
	  fit on the 4,000-clip seeded train subsample of the §2 diagnostic (r2_wavlm_diag: seed 7).
	The fitted projection is FIXED and applied to every output token (ssamba_spatial.attach_eraser) through a new checkpoint
	= the source encoder + meta['erase'] {proj_left, proj_right, bias} + meta['erase_info'], so every eval path (speech
	probe, frozen spatial lineareval, R² diagnostic) reads erased tokens. --src random:<stats ckpt> = the random-init
	control (torch seed 0, as the §2 floor row), fit on its own features.
	Check printed: max |cross-covariance(erased X, Z)| relative to before (should be ~0 on the fit data).
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common.utils_module as at_module  # noqa: E402
import ssamba_spatial  # noqa: E402
import wavlm_spatial as ws  # noqa: E402
from ssamba_spatial_pretrain import TarMicSigDataset, IndexedDataset, stft_reim, seg_columns, WIN_LEN, WIN_SHIFT_RATIO, NFFT  # noqa: E402
from r2_wavlm_diag import load_model  # noqa: E402
from wavlm_seg_pool import column_map  # noqa: E402


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--src', required=True, help='encoder_*.pth, or random:<stats encoder_*.pth>')
	ap.add_argument('--out', required=True, help='erased checkpoint path (encoder_final.pth)')
	ap.add_argument('--tar', default='/scratch200/yotams2/SAC-SAR-SSL/data/MicSig/simu_pretrain.tar')
	ap.add_argument('--n-train', type=int, default=4000)
	ap.add_argument('--seed', type=int, default=7)
	ap.add_argument('--k', type=int, default=32, help='PCs per WavLM layer')
	ap.add_argument('--layers', default='13,5')
	args = ap.parse_args()
	from concept_erasure import LeaceEraser
	import concept_erasure
	dev = 'cuda'
	t0 = time.time()
	layers = [int(x) for x in args.layers.split(',')]
	ds = TarMicSigDataset(args.tar, 'pretrain', 50000)
	idx = sorted(np.random.default_rng(args.seed).choice(len(ds), args.n_train, replace=False).tolist())
	ld = torch.utils.data.DataLoader(torch.utils.data.Subset(IndexedDataset(ds), idx), batch_size=64, shuffle=False, num_workers=5)
	m = load_model(args.src, dev)
	wl = ws.load_wavlm().to(dev).eval()
	stft = at_module.STFT(win_len=WIN_LEN, win_shift_ratio=WIN_SHIFT_RATIO, nfft=NFFT).to(dev)
	X, Z, M = [], {L: [] for L in layers}, None
	with torch.no_grad():
		for sig, _ in ld:
			sig = sig.to(dev).float()
			_, reim = stft_reim(stft, sig)
			h = m.encoder._encode_with_mamba((m.ipd(reim) - m.in_mean) / m.in_std)
			X.append(seg_columns(h, centre=False).reshape(-1, h.shape[-1]).double())
			hs = wl(input_values=sig[..., :2].mean(-1), output_hidden_states=True).hidden_states
			if M is None:
				col, _, _ = column_map(hs[0].shape[1])
				M = torch.zeros(16, hs[0].shape[1], device=dev)
				M[torch.as_tensor(col, device=dev), torch.arange(hs[0].shape[1], device=dev)] = 1.0
				M = M / M.sum(1, keepdim=True)
			for L in layers:
				Z[L].append(torch.einsum('cf,bfd->bcd', M, hs[L - 1].float()).reshape(-1, 768).double())
	X = torch.cat(X)
	pcs, evr = [], {}
	for L in layers:
		Y = torch.cat(Z[L]); Y = Y - Y.mean(0)
		U, S, V = torch.linalg.svd(Y, full_matrices=False)
		pcs.append(Y @ V[:args.k].T)
		evr[f'L{L}'] = float((S[:args.k] ** 2).sum() / (S ** 2).sum())
	Zc = torch.cat(pcs, 1)
	print(f'[fit] X {tuple(X.shape)}, Z {tuple(Zc.shape)} (top-{args.k} PCs explain {evr}) ({time.time() - t0:.0f} s)', flush=True)
	er = LeaceEraser.fit(X, Zc)
	cov = lambda A, B: (A - A.mean(0)).T @ (B - B.mean(0)) / A.shape[0]
	before = cov(X, Zc).abs().max().item(); after = cov(er(X), Zc).abs().max().item()
	rank = er.proj_left.shape[1]
	dvar = float(((X - er(X)) ** 2).sum() / ((X - X.mean(0)) ** 2).sum())
	print(f'[fit] LEACE rank {rank}; max |cov(X, Z)| {before:.4g} -> {after:.3g}; removed {dvar:.2%} of X variance', flush=True)
	assert after < 1e-6 * max(before, 1.0), 'erasure did not zero the cross-covariance on the fit data'
	if args.src.startswith('random:'):
		meta = dict(torch.load(args.src[7:], map_location='cpu', weights_only=False)['meta'])
		sd = {ssamba_spatial.SPATIAL_PREFIX + k: v.detach().cpu() for k, v in m.encoder.state_dict().items()}
	else:
		ck = torch.load(args.src, map_location='cpu', weights_only=False)
		meta, sd = dict(ck['meta']), ck['state_dict']
	meta['erase'] = {'proj_left': er.proj_left.float().cpu(), 'proj_right': er.proj_right.float().cpu(), 'bias': er.bias.float().cpu()}
	meta['erase_info'] = {'src': args.src, 'method': f'LEACE, concept_erasure {getattr(concept_erasure, "__version__", "0.2.4")} LeaceEraser.fit defaults',
						  'X': 'seg columns (mean over freq rows), not within-clip centred', 'Z': f'WavLM Base+ top-{args.k} PCs of {layers}',
						  'fit_clips': len(idx), 'seed': args.seed, 'rank': rank, 'pca_evr': evr, 'xcov_before': before, 'xcov_after': after,
						  'x_var_removed': dvar}
	os.makedirs(os.path.dirname(args.out), exist_ok=True)
	torch.save({'state_dict': sd, 'meta': meta}, args.out + '.tmp'); os.replace(args.out + '.tmp', args.out)
	print(f'[done] {args.out} ({time.time() - t0:.0f} s): {json.dumps(meta["erase_info"])}', flush=True)


if __name__ == '__main__':
	main()
