"""
	Held-out checks of stage-2 runs (stage2_pretrain.py) on clips no run trained or validated on (simu_pretrain.tar
	'pretest', 4,000 clips; --n of them):
	1. dependence between the two encoders: debiased linear CKA (unbiased HSIC, the training penalty's estimator) between
	   the spectral encoder's pooled embedding and the frozen spatial encoder's pooled embedding (unmasked clips),
	   over all n clips at once and as the mean over batches of 128 (the training estimate), + plain (biased) linear CKA;
	2. decoder-shuffle test: the decoder loss (masked spatial columns, the training loss) with both inputs from the clip,
	   with the spatial tokens from another clip (cross-clip spatial donor: rolled by one in the batch), and with the
	   spectral tokens from another clip; per ipd16 channel. Fixed seed, so every run sees the same masks and donors.
	A random-init spectral encoder (seed 0, a run's input statistics) gives the CKA floor of the front end.
	Usage: python stage2_heldout.py --tar <simu_pretrain.tar> --out <json> --runs S2a=<exp dir> S2b=<exp dir> [--tag final]
"""
import argparse
import json
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common.utils_module as at_module  # noqa: E402
import joint_pretrain as jp  # noqa: E402
import stage2_pretrain as s2  # noqa: E402
from ssamba_spatial_pretrain import NFFT, WIN_LEN, WIN_SHIFT_RATIO, TarMicSigDataset  # noqa: E402
from swap_pretrain import CH_NAMES, SwapPretrain  # noqa: E402


def linear_cka(x, y):
	x, y = x - x.mean(0), y - y.mean(0)
	return float((x.T @ y).norm() ** 2 / ((x.T @ x).norm() * (y.T @ y).norm()))


@torch.no_grad()
def run_one(model, stft_mod, loader, dev, with_decoder, seed=4321):
	torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
	E_spec, E_spat, batch_cka, tot, n = [], [], [], {}, 0
	for sig in loader:
		sig = sig.to(dev)
		B = sig.shape[0]
		Xs = model.spec_input(sig)
		h_spec = model.spec._encode_with_mamba(Xs)[:, 1:].float()
		Xa, w = model.spat_input(sig, stft_mod)
		h_u = model.spat_tokens(Xa, None)[:, 1:]
		e_spec, e_spat = h_spec.mean(1), h_u.mean(1)
		E_spec.append(e_spec.cpu()); E_spat.append(e_spat.cpu())
		if B >= 8:
			batch_cka.append(float(SwapPretrain.debiased_cka(e_spec, e_spat)))
		if with_decoder:
			cmask = jp.column_mask(B, model.spat_mask_cols, device=dev)
			h_m = model.spat_tokens(Xa, cmask)[:, 1:]
			cols = cmask if model.dec_loss_cols == 'masked' else None
			toks = {'spec': h_spec, 'spat': h_m}
			for name, t in (('', toks), ('_shufspat', {**toks, 'spat': h_m.roll(1, dims=0)}),
							('_shufspec', {**toks, 'spec': h_spec.roll(1, dims=0)})):
				d, _ = model.dec_losses(t, Xa, w, cols)
				for k, v in d.items():
					tot[k + name] = tot.get(k + name, 0.0) + float(v) * B
		n += B
	E_spec, E_spat = torch.cat(E_spec).double(), torch.cat(E_spat).double()
	res = {'n': n, 'cka_debiased_all': float(SwapPretrain.debiased_cka(E_spec, E_spat)),
		   'cka_debiased_batch_mean': float(np.mean(batch_cka)), 'cka_linear_all': linear_cka(E_spec, E_spat),
		   'emb_std_spec': float(E_spec.std(0).mean())}
	res.update({k: v / n for k, v in tot.items()})
	if with_decoder:
		for c in ['dec'] + [f'dec_{x}' for x in CH_NAMES]:
			res[f'{c}_shufspat_cost'] = res[f'{c}_shufspat'] - res[c]
			res[f'{c}_shufspec_cost'] = res[f'{c}_shufspec'] - res[c]
	return res


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--tar', required=True)
	ap.add_argument('--out', required=True)
	ap.add_argument('--runs', nargs='+', required=True, help='name=<stage2 exp dir>')
	ap.add_argument('--tag', default='final')
	ap.add_argument('--n', type=int, default=2000)
	ap.add_argument('--bs', type=int, default=128)
	ap.add_argument('--no-random', action='store_true')
	args = ap.parse_args()
	dev = 'cuda' if torch.cuda.is_available() else 'cpu'
	ds = TarMicSigDataset(args.tar, 'pretest', args.n)
	loader = torch.utils.data.DataLoader(ds, batch_size=args.bs, shuffle=False, num_workers=4)
	stft_mod = at_module.STFT(win_len=WIN_LEN, win_shift_ratio=WIN_SHIFT_RATIO, nfft=NFFT).to(dev)
	out = {'split': 'pretest', 'n': len(ds), 'tag': args.tag, 'runs': {}}
	first = None
	for spec in args.runs:
		name, d = spec.split('=', 1)
		a = json.load(open(os.path.join(d, 'args.json')))
		st = torch.load(os.path.join(d, f'stage2_{args.tag}.pth'), map_location='cpu', weights_only=False)
		model = s2.Stage2(a['spat_ckpt'], a['spat_mask_cols'], a['dec_loss_cols'], a['spec_mask_patch'], 10.0, 1.0,
						  10.0, 0.1, 0.0, use_checkpointing=False)
		model.spec.load_state_dict(st['spec'], strict=True)
		model.decoder.load_state_dict(st['decoder'], strict=True)
		model.spec_mean.fill_(st['spec_mean']); model.spec_std.fill_(st['spec_std'])
		assert s2.sd_sha256(model.spat_wrap.state_dict()) == st['spat_sha256'], 'spatial encoder differs from training'
		model = model.to(dev).eval()
		out['runs'][name] = {'dir': d, 'hsic_lambda': a['hsic_lambda'], **run_one(model, stft_mod, loader, dev, True)}
		print(name, json.dumps(out['runs'][name]), flush=True)
		first = first or (a, st)
		del model; torch.cuda.empty_cache()
	if not args.no_random and first is not None:
		a, st = first
		torch.manual_seed(0)
		model = s2.Stage2(a['spat_ckpt'], a['spat_mask_cols'], a['dec_loss_cols'], a['spec_mask_patch'], 10.0, 1.0,
						  10.0, 0.1, 0.0, use_checkpointing=False)
		model.spec_mean.fill_(st['spec_mean']); model.spec_std.fill_(st['spec_std'])
		model = model.to(dev).eval()
		out['runs']['random_init_spec'] = run_one(model, stft_mod, loader, dev, False)
		print('random_init_spec', json.dumps(out['runs']['random_init_spec']), flush=True)
	os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
	with open(args.out, 'w') as f:
		json.dump(out, f, indent=1)


if __name__ == '__main__':
	main()
