"""
	Reverse stage 2 (a) residual sanity diagnostic (Yotam 2026-12-02 09:00, item D1).
	The room-check residual probes (wavlm_L{5,10,13}r) landed at the random floor although the SAC cues explain R^2 ~ 0
	of each layer on preval (wavlm_pool.py). This script compares, on the downstream eval clips (simu_ds test R1-R8,
	4.112 s, read exactly as dataset.FixMicSigDataset) and on preval clips (the pretraining distribution):
	  - the 5 SAC cues: mean / std / min / max vs cues_pretrain.npy (distribution shift, NaN, constants);
	  - per layer: total variance of the centred embedding e vs of the subtracted term [c, 1] @ B, held-out R^2 of the fit
	    on these clips, mean per-clip norm of e vs of [c, 1] @ B (what the LayerNorm head sees), raw-vs-resid correlation.
	Also writes wavlm_resid_zero.npz (B = 0 for every layer) for the zero-coefficient sanity probe.
"""
import argparse, glob, json, os, sys
import numpy as np
import soundfile
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wavlm_spatial as ws  # noqa: E402
from ssamba_spatial_pretrain import TarMicSigDataset  # noqa: E402

LAYERS = (5, 10, 13)
CUE_NAMES = None


def stats(C):
	return {'mean': C.mean(0).round(4).tolist(), 'std': C.std(0).round(4).tolist(), 'min': C.min(0).round(4).tolist(),
			'max': C.max(0).round(4).tolist(), 'nan': int((~np.isfinite(C)).sum())}


def analyse(E, C, B):
	X = np.c_[C, np.ones(len(C))]
	out = {}
	for k in LAYERS:
		e = E[k].astype(np.float64); P = X @ B[k]
		r = e - P
		ec = e - e.mean(0)
		out[f'L{k}'] = {
			'R2_fit_on_these_clips': float(1 - ((r - 0) ** 2).sum() / (ec ** 2).sum()),
			'var_e': float((ec ** 2).sum(1).mean()), 'var_cB': float(((P - P.mean(0)) ** 2).sum(1).mean()),
			'norm_e': float(np.linalg.norm(e, axis=1).mean()), 'norm_cB': float(np.linalg.norm(P, axis=1).mean()),
			'norm_resid': float(np.linalg.norm(r, axis=1).mean()),
			'corr_raw_resid_centred': float((ec * (r - r.mean(0))).sum() / np.sqrt((ec ** 2).sum() * ((r - r.mean(0)) ** 2).sum())),
		}
	return out


def run(model, sigs, dev, bs=32):
	E = {k: [] for k in LAYERS}; C = []
	for i in range(0, len(sigs), bs):
		sig = torch.as_tensor(np.stack(sigs[i:i + bs])).to(dev).float()
		e = ws.pooled_layers(model, sig[..., :2].mean(-1), LAYERS)
		C.append(ws.sac_cues(sig[..., :2]).cpu().numpy())
		for k in LAYERS:
			E[k].append(e[k].cpu().numpy())
	return {k: np.concatenate(v) for k, v in E.items()}, np.concatenate(C)


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--targets', default='/scratch200/yotams2/SAC-SAR-SSL/exp/wavlm_targets')
	ap.add_argument('--simu-ds', default='/scratch200/yotams2/SAC-SAR-SSL/data/MicSig/simu_ds')
	ap.add_argument('--tar', default='/scratch200/yotams2/SAC-SAR-SSL/data/MicSig/simu_pretrain.tar')
	ap.add_argument('--per-room', type=int, default=100)
	args = ap.parse_args()
	npz = np.load(os.path.join(args.targets, 'wavlm_resid.npz'))
	B = {k: npz[f'B_L{k}'].astype(np.float64) for k in LAYERS}
	zero = os.path.join(args.targets, 'wavlm_resid_zero.npz')
	np.savez(zero, **{f'B_L{k}': np.zeros_like(npz[f'B_L{k}']) for k in LAYERS})
	print(f'[zero] wrote {zero}', flush=True)
	from ssamba_spatial_pretrain import SAC_FEATURES
	res = {'cue_names': list(SAC_FEATURES)}
	Ctr = np.load(os.path.join(args.targets, 'cues_pretrain.npy'))
	res['cues_pretrain_npy'] = stats(Ctr)
	dev = 'cuda'
	model = ws.load_wavlm().to(dev).eval()
	# downstream eval clips, read as dataset.FixMicSigDataset (soundfile, float64 -> float32), full 4.112 s
	sigs = []
	for r in range(1, 9):
		files = sorted(glob.glob(os.path.join(args.simu_ds, 'test', f'R{r}', '*.wav')),
					   key=lambda f: int(os.path.basename(f)[:-4]) if os.path.basename(f)[:-4].isdigit() else 1e9)
		files = [f for f in files if os.path.basename(f)[:-4].isdigit()][:args.per_room]
		for f in files:
			s, fs = soundfile.read(f)
			assert fs == 16000, fs
			sigs.append(s.astype(np.float32))
	print(f'[simu_ds test] {len(sigs)} clips, shape {sigs[0].shape}, abs max {max(np.abs(s).max() for s in sigs):.3f}', flush=True)
	E, C = run(model, sigs, dev)
	res['simu_ds_test'] = {'cues': stats(C), 'layers': analyse(E, C, B), 'n': len(sigs), 'shape': list(sigs[0].shape)}
	# preval (pretraining distribution): first 800 clips
	va = TarMicSigDataset(args.tar, 'preval', None)
	sv = [va[i] for i in range(800)]
	print(f'[preval] {len(sv)} clips, shape {sv[0].shape}, abs max {max(np.abs(s).max() for s in sv):.3f}', flush=True)
	E2, C2 = run(model, sv, dev)
	res['preval'] = {'cues': stats(C2), 'layers': analyse(E2, C2, B), 'n': len(sv), 'shape': list(sv[0].shape)}
	# consistency with the precomputed preval embeddings (same clips, same code)
	pre = np.load(os.path.join(args.targets, 'wavlm_preval_L5.npy'))[:800].astype(np.float32)
	res['preval']['L5_vs_precomputed_max_abs_diff'] = float(np.abs(pre - E2[5]).max())
	res['preval']['cues_vs_precomputed_max_abs_diff'] = float(np.abs(np.load(os.path.join(args.targets, 'cues_preval.npy'))[:800] - C2).max())
	print(json.dumps(res, indent=1), flush=True)
	with open(os.path.join(args.targets, 'resid_diag.json'), 'w') as f:
		json.dump(res, f, indent=1)


if __name__ == '__main__':
	main()
