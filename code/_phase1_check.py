""" Phase 1 dry-run checks (Yotam 11-28, P2 / P3), on the reference checkpoint pilotc_v1bA_noanc_l01/joint_final.pth and
real paired-v2 training batches:
  1. flags off: the edited trainer (_swap_pretrain_v1.py) gives the same state-dict keys and exactly the same loss terms
     as the trainer before the edit (_swap_pretrain_v1_ref.py, a verbatim copy) on the same batch.
  2. P3 (--dec-spat-bandpool): strict load of the reference weights (no new parameters); decoder memory = 129 spectral +
     16 spatial tokens; the encoder outputs (what the probes read: patch tokens, cls dropped, mean over rows x columns)
     are identical to flags off.
  3. P2 (--clip-target-lambda): only clip_head.* / clip_mean / clip_std are new; clip statistics on 10 training batches;
     z-scored targets have mean ~0 / std ~1 per component; the per-frame swap terms equal flags-off exactly.
Usage: python _phase1_check.py
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common.utils_module as at_module  # noqa: E402
import _swap_pretrain_v1 as new  # noqa: E402
import _swap_pretrain_v1_ref as ref  # noqa: E402
from ssamba_spatial_pretrain import NFFT, WIN_LEN, WIN_SHIFT_RATIO  # noqa: E402

X = '/scratch200/yotams2/SAC-SAR-SSL/exp/joint_pretrain/pilotc_v1bA_noanc_l01'
dev = 'cuda'
a = json.load(open(f'{X}/args.json'))
sd = torch.load(f'{X}/joint_final.pth', map_location='cpu', weights_only=False)['model']
stft_mod = at_module.STFT(win_len=WIN_LEN, win_shift_ratio=WIN_SHIFT_RATIO, nfft=NFFT).to(dev)


def build(mod, **kw):
	m = mod.SwapPretrain(a['mask_cols'], a['recon_lambda'], a['classif_lambda'], a['swap_lambda'], a['own_scale'],
						 tsac={'spec': (a['tsac_lambda_spec'], a['tsac_sigma_spec'], a['tsac_temp_spec']),
							   'spat': (a['tsac_lambda_spat'], a['tsac_sigma_spat'], a['tsac_temp_spat'])},
						 d_rir=768, **kw).to(dev)
	m.set_v1_targets(a['v1_teacher'], a['v1_teacher_stats'], a['v1_rir_dir'], dev, pca_spec=a['tsac_pca_spec'],
					 pca_spat=a['tsac_pca_spat'], spat_l2=True)
	return m


ds = new.PairedDataset(a['tar'], 0, 12000)
torch.manual_seed(0)
sig3, ids = next(iter(torch.utils.data.DataLoader(ds, batch_size=32, shuffle=True, num_workers=4)))
sig3, ids = sig3.to(dev), ids.to(dev)


def losses(m):
	m.eval()
	with torch.no_grad():
		o = m(sig3, stft_mod, diag=True, ids=ids)
	return {k: float(v) for k, v in o.items()}


# 1
m_ref, m_off = build(ref), build(new)
assert set(m_ref.state_dict()) == set(m_off.state_dict()), set(m_ref.state_dict()) ^ set(m_off.state_dict())
m_ref.load_state_dict(sd); m_off.load_state_dict(sd)
lr_, lo_ = losses(m_ref), losses(m_off)
assert set(lr_) == set(lo_), set(lr_) ^ set(lo_)
d = max(abs(lr_[k] - lo_[k]) for k in lr_)
print(f'[check 1] flags off vs pre-edit trainer: same {len(m_ref.state_dict())} state-dict keys, {len(lr_)} loss terms, '
	  f'max |diff| {d:.2e}; swap {lo_["swap"]:.5f}, tsac_spec {lo_["tsac_spec"]:.5f}, tsac_spat {lo_["tsac_spat"]:.5f}', flush=True)
assert d < 1e-5
del m_ref

# 2
m3 = build(new, dec_spat_bandpool=True)
m3.load_state_dict(sd)  # strict: P3 adds no parameters
m3.eval()  # as m_off (eval since check 1): stochastic layers off for the embedding comparison
with torch.no_grad():
	spec, spat, tgt, w, _, _ = m3.views(sig3, stft_mod)
	toks = m3.encode({'spec': spec, 'spat': spat}, None, fusion=False)
	mem = m3.decoder.memory_tokens(toks)
	toks_off = m_off.encode({'spec': spec, 'spat': spat}, None, fusion=False)
emb = lambda t: t[:, 1:].float().mean(dim=1)
de = max(float((emb(toks[k]) - emb(toks_off[k])).abs().max()) for k in toks)
l3 = losses(m3)
print(f'[check 2] P3: strict load OK; decoder memory spec {tuple(mem["spec"].shape)} + spat {tuple(mem["spat"].shape)} '
	  f'(was {tuple(toks["spat"].shape)}); probe embedding (mean of patch tokens) max |diff| vs flags off {de:.1e}; '
	  f'swap with the reference decoder {l3["swap"]:.4f} (flags off {lo_["swap"]:.4f}; untrained for this input)', flush=True)
assert mem['spat'].shape[1] == 16 and de == 0.0

# 3
m2 = build(new, clip_target_lambda=1.0, clip_target_variant=os.environ.get('P2_VARIANT', 'v4'))
miss, unexp = m2.load_state_dict(sd, strict=False)
assert not unexp and sorted(miss) == ['clip_head.bias', 'clip_head.weight', 'clip_mean', 'clip_std'], (miss, unexp)


class First(torch.utils.data.Dataset):
	def __len__(self):
		return len(ds)

	def __getitem__(self, i):
		return ds.clips[ds.targets[i]]


n = m2.clip_target_stats(stft_mod, torch.utils.data.DataLoader(First(), batch_size=128, shuffle=True, num_workers=4,
															   generator=torch.Generator().manual_seed(1)), dev, n_batches=10)
l2 = losses(m2)
with torch.no_grad():
	m2.views(sig3, stft_mod)
	z = (m2._clip_raw - m2.clip_mean) / m2.clip_std
print(f'[check 3] P2 variant {m2.clip_variant} {m2.clip_names}: new keys {sorted(miss)}; clip stats from {n} clips; per band (0, 5, 10, 15) mean '
	  + '; '.join(f'{c} ' + '/'.join(f'{float(m2.clip_mean[b, i]):.3f}' for b in (0, 5, 10, 15)) for i, c in enumerate(m2.clip_names))
	  + ' | std ' + '; '.join(f'{c} ' + '/'.join(f'{float(m2.clip_std[b, i]):.3f}' for b in (0, 5, 10, 15)) for i, c in enumerate(m2.clip_names)), flush=True)
print(f'[check 3] held-out batch z: mean {z.mean(dim=(0, 1)).tolist()} std {z.std(dim=(0, 1)).tolist()}; '
	  f'swap_clip at an untrained head {l2["swap_clip"]:.3f} (' + ', '.join('%s %.3f' % (c, l2['swap_clip_' + c]) for c in m2.clip_names) + '); '
	  f'shuf spat {l2["swap_clip_shufspat"]:.3f}', flush=True)
dsw = max(abs(l2[f'swap_{c}'] - lo_[f'swap_{c}']) for c in new.CH_NAMES)
assert dsw < 1e-5, dsw
print(f'[check 3] per-frame swap terms unchanged with P2 on: max |diff| {dsw:.1e}', flush=True)
print('[ok] all checks passed')
