"""
	Reverse stage 2, step (a) (Yotam 2026-12-01): precompute the frozen WavLM Base+ targets of every pretraining clip.
	Splits as ipd16_sac: 'pretrain' (first 50,000, the training set) and 'preval' (all), unpaired-4s v1, same order as
	TarMicSigDataset, so row i = dataset index i.
	Per split, in --out-dir:
	  wavlm_<split>_L{5,10,13}.npy  (N, 768) fp16: mean over frames of hidden_states[k - 1], mid channel (wavlm_spatial)
	  cues_<split>.npy              (N, 5) fp32: the 5 SAC spatial cues (wavlm_spatial.sac_cues)
	Then the residual fit (train only): per layer, least squares B (6, 768) of the embedding on [cues, 1];
	  wavlm_resid.npz: B_L5 / B_L10 / B_L13, and R^2 of that fit on preval (how much of each layer the cues explain)
	  wavlm_<split>_L{k}_resid.npy: the residual embeddings (fp16)
	info.json: shapes, timings, fit R^2 per layer (pooled over dims, variance-weighted).
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wavlm_spatial as ws  # noqa: E402
from ssamba_spatial_pretrain import TarMicSigDataset  # noqa: E402

LAYERS = (5, 10, 13)


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--tar', required=True)
	ap.add_argument('--out-dir', required=True)
	ap.add_argument('--num-train', type=int, default=50000)
	ap.add_argument('--bs', type=int, default=64)
	ap.add_argument('--num-workers', type=int, default=5)
	ap.add_argument('--max-clips', type=int, default=None, help='smoke only')
	args = ap.parse_args()
	os.makedirs(args.out_dir, exist_ok=True)
	dev = 'cuda'
	model = ws.load_wavlm().to(dev).eval()
	info = {'model': ws.MODEL_ID, 'layers': LAYERS, 'args': vars(args)}
	t0 = time.time()
	for split, n in (('pretrain', args.num_train), ('preval', None)):
		ds = TarMicSigDataset(args.tar, split, n)
		N = len(ds) if args.max_clips is None else min(len(ds), args.max_clips)
		loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, range(N)), batch_size=args.bs, shuffle=False,
											 num_workers=args.num_workers)
		E = {k: np.zeros((N, 768), np.float16) for k in LAYERS}
		C = np.zeros((N, 5), np.float32)
		i = 0
		for sig in loader:
			sig = sig.to(dev).float()
			with torch.no_grad():
				e = ws.pooled_layers(model, sig[..., :2].mean(-1), LAYERS)
				c = ws.sac_cues(sig[..., :2])
			b = sig.shape[0]
			for k in LAYERS:
				E[k][i:i + b] = e[k].cpu().numpy().astype(np.float16)
			C[i:i + b] = c.cpu().numpy()
			i += b
			if (i // b) % 100 == 0:
				print(f'[{split}] {i} / {N} ({time.time() - t0:.0f} s)', flush=True)
		assert i == N and np.isfinite(C).all() and all(np.isfinite(E[k]).all() for k in LAYERS)
		for k in LAYERS:
			np.save(os.path.join(args.out_dir, f'wavlm_{split}_L{k}.npy'), E[k])
		np.save(os.path.join(args.out_dir, f'cues_{split}.npy'), C)
		info[split] = {'clips': N, 'sec': round(time.time() - t0)}
		print(f'[{split}] done: {N} clips', flush=True)
	# residual fit on the training split, R^2 on preval
	Ctr = np.load(os.path.join(args.out_dir, 'cues_pretrain.npy')).astype(np.float64)
	Cva = np.load(os.path.join(args.out_dir, 'cues_preval.npy')).astype(np.float64)
	Xtr, Xva = np.c_[Ctr, np.ones(len(Ctr))], np.c_[Cva, np.ones(len(Cva))]
	out, r2 = {}, {}
	for k in LAYERS:
		Etr = np.load(os.path.join(args.out_dir, f'wavlm_pretrain_L{k}.npy')).astype(np.float64)
		Eva = np.load(os.path.join(args.out_dir, f'wavlm_preval_L{k}.npy')).astype(np.float64)
		B = np.linalg.lstsq(Xtr, Etr, rcond=None)[0]
		out[f'B_L{k}'] = B.astype(np.float32)
		Rva = Eva - Xva @ B
		r2[f'L{k}'] = float(1 - (Rva ** 2).sum() / ((Eva - Eva.mean(0)) ** 2).sum())
		for split, E_, X_ in (('pretrain', Etr, Xtr), ('preval', Eva, Xva)):
			np.save(os.path.join(args.out_dir, f'wavlm_{split}_L{k}_resid.npy'), (E_ - X_ @ B).astype(np.float16))
		print(f'[resid] L{k}: SAC cues explain R^2 {r2[f"L{k}"]:.4f} of the pooled embedding (preval)', flush=True)
	np.savez(os.path.join(args.out_dir, 'wavlm_resid.npz'), **out)
	info['cue_fit_r2_preval'] = r2
	with open(os.path.join(args.out_dir, 'info.json'), 'w') as f:
		json.dump(info, f, indent=1)
	print(f'[done] {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
	main()
