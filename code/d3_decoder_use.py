""" Phase 0 D3 (Yotam 11-28, eval only): does the swap decoder use the spatial tokens, or only a global room vector?

For each checkpoint, on the fixed validation triplets of check 4 (swap_shufdiag.py: val pairing seed 12345, the run's own
paired validation split, the same model loading):
  1. Cross-attention mass. Every decoder layer's cross-attention weights (averaged over heads) are captured with
     need_weights=True. Reported per layer: the share of attention that the 256 target-patch queries put on the spatial
     tokens (cls and patch tokens split out), against the spatial share of the memory tokens (the uniform-attention
     value), overall and per frequency row of the queries (4 bands).
  2. Swap error when the spatial (or spectral) tokens are replaced, on check 4's scale (per channel and band:
     sum W (pred - T)^2 / sum W (T - mu_f)^2; 1.0 = the per-bin prior):
       normal          as trained;
       spat_mean       every spatial token (cls included) -> the mean of its patch tokens, broadcast: only a global
                       room vector reaches the decoder;
       spat_freqmean   each spatial patch token -> the mean over the time columns of its frequency row (cls kept):
                       per-band room information, no time structure;
       spat_shuf       spatial tokens from another scene (check 4's donor rule);
       spec_mean, spec_freqmean, spec_shuf   the same for the spectral tokens.
     Caveat: the mean-pooled inputs are off the training distribution, so their cost is an upper bound on the
     information lost. Read: spat_mean cost << spat_shuf cost -> the decoder needs only a global room vector.
Usage: python d3_decoder_use.py <out json> <label>=<exp dir>:<ckpt> [...]
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common.utils_module as at_module  # noqa: E402
import swap_pretrain as sp  # noqa: E402
from ssamba_spatial_pretrain import NFFT, WIN_LEN, WIN_SHIFT_RATIO  # noqa: E402
from swap_shufdiag import donors, BANDS, BAND_NAMES  # noqa: E402

CONDS = ['normal', 'spat_mean', 'spat_freqmean', 'spat_shuf', 'spec_mean', 'spec_freqmean', 'spec_shuf']


def grid(t, n_rows):
	""" (B, 1 + rows * cols, D) -> cls (B, 1, D), patches (B, rows, cols, D); tokens are frequency-major. """
	B, N, D = t.shape
	assert (N - 1) % n_rows == 0, (N, n_rows)
	return t[:, :1], t[:, 1:].reshape(B, n_rows, (N - 1) // n_rows, D)


def mean_all(t, n_rows):
	_, p = grid(t, n_rows)
	return p.mean(dim=(1, 2), keepdim=True).flatten(1, 2).expand(-1, t.shape[1], -1)


def mean_freq(t, n_rows):
	c, p = grid(t, n_rows)
	return torch.cat([c, p.mean(dim=2, keepdim=True).expand_as(p).flatten(1, 2)], 1)


class AttnCapture:
	def __init__(self, decoder):
		self.w = []
		for layer in decoder.dec.layers:
			mha = layer.multihead_attn
			orig = mha.forward

			def f(*a, _orig=orig, **kw):
				kw['need_weights'], kw['average_attn_weights'] = True, True
				o = _orig(*a, **kw)
				if self.on:
					self.w.append(o[1].detach())
				return o
			mha.forward = f
		self.on = False


def load(label, exp, ck, dev):
	a = json.load(open(os.path.join(exp, 'args.json')))
	model = sp.SwapPretrain(a['mask_cols'], a['recon_lambda'], a['classif_lambda'], a['swap_lambda'], a['own_scale'],
							sac_lambda=a.get('sac_lambda', 0.0), ctr_head=a.get('ctr_head', False)).to(dev)
	sd = torch.load(os.path.join(exp, ck), map_location='cpu', weights_only=False)['model']
	skipped = sorted(k for k in sd if k.startswith('lat_pred.'))
	model.load_state_dict({k: v for k, v in sd.items() if k not in skipped})
	model.eval()
	return model, a


@torch.no_grad()
def run(model, loader, stft_mod, dev, k):
	rows = {s: model.streams[s].n_rows for s in ('spec', 'spat')}
	cap = AttnCapture(model.decoder)
	z = lambda: torch.zeros(4, 256, dtype=torch.float64, device=dev)
	err = {c: z() for c in CONDS}
	sw, swx, swx2 = z(), z(), z()
	L = len(model.decoder.dec.layers)
	att = {'spat_all': torch.zeros(L, 16, dtype=torch.float64), 'spat_cls': torch.zeros(L, 16, dtype=torch.float64),
		   'spec_cls': torch.zeros(L, 16, dtype=torch.float64)}
	n_q, n_clips, ntok = 0, 0, None
	for sig3, ids in loader:
		sig3, ids = sig3.to(dev), ids.to(dev)
		spec, spat, tgt, w, _, _ = model.views(sig3, stft_mod)
		W = torch.cat([torch.ones_like(w), torch.ones_like(w), w, w], 1).double()
		T = tgt.double()
		toks = model.encode({'spec': spec, 'spat': spat}, None, fusion=False)
		B = T.shape[0]
		ntok = {s: toks[s].shape[1] for s in toks}
		ok_spec = (ids[None, :, 1, 0] != ids[:, None, 0, 0]).cpu()
		ok_spat = (ids[None, :, 2, 1] != ids[:, None, 0, 1]).cpu()
		d_spec, _ = donors(ok_spec, k)
		d_spat, _ = donors(ok_spat, k)
		ts, ta = toks['spec'], toks['spat']
		plan = {'normal': (ts, ta), 'spat_mean': (ts, mean_all(ta, rows['spat'])), 'spat_freqmean': (ts, mean_freq(ta, rows['spat'])),
				'spat_shuf': (ts, ta[d_spat.to(dev)]), 'spec_mean': (mean_all(ts, rows['spec']), ta),
				'spec_freqmean': (mean_freq(ts, rows['spec']), ta), 'spec_shuf': (ts[d_spec.to(dev)], ta)}
		for c, (a_spec, a_spat) in plan.items():
			cap.on, cap.w = c == 'normal', []
			pred = model.decoder({'spec': a_spec, 'spat': a_spat}).float()
			cap.on = False
			img = F.fold(pred.transpose(1, 2), output_size=(256, 256), kernel_size=16, stride=16).double()
			err[c] += (W * (img - T) ** 2).sum(dim=(0, 3))
			if c == 'normal':
				ns = ntok['spec']
				for li, wl in enumerate(cap.w):  # (B, 256 queries, n_spec + n_spat)
					wl = wl.double().reshape(B, 16, 16, -1)  # queries: patch rows (frequency) x columns (time)
					att['spat_all'][li] += wl[..., ns:].sum(-1).sum(dim=(0, 2)).cpu()
					att['spat_cls'][li] += wl[..., ns].sum(dim=(0, 2)).cpu()
					att['spec_cls'][li] += wl[..., 0].sum(dim=(0, 2)).cpu()
		sw += W.sum(dim=(0, 3)); swx += (W * T).sum(dim=(0, 3)); swx2 += (W * T ** 2).sum(dim=(0, 3))
		n_q += B * 16; n_clips += B
	var_f = swx2 - swx ** 2 / sw.clamp_min(1e-12)
	res = {'n_clips': n_clips, 'tokens': ntok, 'rows': rows, 'bands': BAND_NAMES, 'channels': list(sp.CH_NAMES),
		   'uniform_spat_share': ntok['spat'] / (ntok['spat'] + ntok['spec'])}
	for c in CONDS:
		res[c] = [[float(err[c][ch, lo:hi].sum() / var_f[ch, lo:hi].sum()) for lo, hi in BANDS] for ch in range(4)]
		res[c + '_mean4'] = float(np.mean([res[c][ch][-1] for ch in range(4)]))
	# v (16 query rows,): each row summed over n_clips x 16 queries; n_q = n_clips x 16 (fixed 11-28: the first run
	# divided by n_q / 4 per band and n_q overall, 16x too large; that job's JSON is corrected in post, x 1/16)
	qb = lambda v: [float(v[r * 4:(r + 1) * 4].sum() / (n_q * 4)) for r in range(4)] + [float(v.sum() / (n_q * 16))]
	res['attention'] = {name: [qb(v[li]) for li in range(L)] for name, v in att.items()}  # per layer: 4 query bands + all
	return res


def main():
	out, specs = sys.argv[1], sys.argv[2:]
	dev = 'cuda'
	stft_mod = at_module.STFT(win_len=WIN_LEN, win_shift_ratio=WIN_SHIFT_RATIO, nfft=NFFT).to(dev)
	allres = {}
	for s in specs:
		label, rest = s.split('=', 1)
		exp, ck = rest.split(':', 1)
		model, a = load(label, exp, ck, dev)
		n_scenes = int(np.load(a['tar'] + '.meta.npz')['n_scenes'])
		ds = sp.PairedDataset(a['tar'], n_scenes - a['val_scenes'], n_scenes, a.get('num_val'), fixed_seed=12345)
		loader = torch.utils.data.DataLoader(ds, batch_size=a['bs'], shuffle=False, num_workers=5, pin_memory=True)
		torch.manual_seed(1234)
		r = run(model, loader, stft_mod, dev, ds.k)
		allres[label] = r
		print(f'\n## {label} ({exp}/{ck}): {r["n_clips"]} targets, tokens {r["tokens"]}, rows {r["rows"]}, '
			  f'uniform spatial share {r["uniform_spat_share"]:.3f}')
		print('| condition | ' + ' | '.join(sp.CH_NAMES) + ' | mean |'); print('|---|' + '---|' * 5)
		for c in CONDS:
			print(f'| {c} | ' + ' | '.join('%.3f' % r[c][ch][-1] for ch in range(4)) + f' | {r[c + "_mean4"]:.3f} |')
		print('attention on spatial tokens per layer (query bands ' + ' / '.join(BAND_NAMES) + '):')
		for li, v in enumerate(r['attention']['spat_all']):
			print(f'  layer {li}: ' + ' / '.join(f'{x:.3f}' for x in v) +
				  f'   (spatial cls {r["attention"]["spat_cls"][li][-1]:.3f}, spectral cls {r["attention"]["spec_cls"][li][-1]:.3f})')
		sys.stdout.flush()
	os.makedirs(os.path.dirname(out), exist_ok=True)
	json.dump(allres, open(out, 'w'), indent=1)
	print(f'\n[done] -> {out}')


if __name__ == '__main__':
	main()
