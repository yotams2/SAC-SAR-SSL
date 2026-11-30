"""
	Checks for the interaural-only input (--input ipd3, card EXP-20261130-interaural), before the dry run:
	1. 'ipd' (ipd16) output of the wrapper is unchanged: equals an independent computation of (log|L|, ILD, cos IPD,
	   sin IPD) from the normalised STFT, and ipd16_sac's checkpoint still loads strictly and gives the same pooled
	   embedding through the wrapper as through the probe-style manual path;
	2. 'ipd3' = exactly channels 1..3 of 'ipd' (ILD, cos IPD, sin IPD): no log|L|, and cos / sin IPD are unit-magnitude
	   (cos^2 + sin^2 = 1 per bin, i.e. not weighted by magnitude);
	3. an ipd3 model builds with in_chans 3 (patch embedding 3 x 16 x 16) and its MPG / MPC targets have 3 * 256 values.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common.utils_module as at_module  # noqa: E402
import ssamba_spatial  # noqa: E402
from ssamba_spatial_pretrain import (NFFT, NT, T_SEC, WIN_LEN, WIN_SHIFT_RATIO, TarMicSigDataset, stft_reim,  # noqa: E402
									 SSAMBASpatialPretrain)

tar, ckpt = sys.argv[1], sys.argv[2]
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
ok = True
ds = TarMicSigDataset(tar, 'preval', 8)
sig = torch.stack([torch.as_tensor(ds[i]) for i in range(8)]).to(dev)
stft_mod = at_module.STFT(win_len=WIN_LEN, win_shift_ratio=WIN_SHIFT_RATIO, nfft=NFFT).to(dev)
_, reim = stft_reim(stft_mod, sig)

w4 = ssamba_spatial.SSAMBASpatialDownstream(ckpt_path=None, fill='none', input_mode='ipd', patch='16x16', n_stft_frames=NT, clip_seconds=T_SEC).to(dev)
w3 = ssamba_spatial.SSAMBASpatialDownstream(ckpt_path=None, fill='none', input_mode='ipd3', patch='16x16', n_stft_frames=NT, clip_seconds=T_SEC).to(dev)
X4, _ = w4.stft_frontend(reim)
X3, _ = w3.stft_frontend(reim)
L = torch.complex(reim[:, 0, ..., 0], reim[:, 0, ..., 1]); R = torch.complex(reim[:, 1, ..., 0], reim[:, 1, ..., 1])
ref = torch.stack([torch.log(L.abs() + 1e-3), torch.log(R.abs() + 1e-3) - torch.log(L.abs() + 1e-3),
				   torch.cos(torch.angle(L * R.conj())), torch.sin(torch.angle(L * R.conj()))], 1)
d4 = (X4[..., :ref.shape[-1]] - ref).abs().max().item()
d3 = (X3 - X4[:, 1:]).abs().max().item()
unit = (X3[:, 1] ** 2 + X3[:, 2] ** 2 - 1).abs().max().item()
print(f'[1] ipd vs independent formula: max diff {d4:.3g}; channels {X4.shape[1]}')
print(f'[2] ipd3 vs ipd[:, 1:]: max diff {d3:.3g}; channels {X3.shape[1]}; max |cos^2 + sin^2 - 1| {unit:.3g}')
ok &= d4 < 1e-5 and d3 == 0 and X3.shape[1] == 3 and unit < 1e-5

wc = ssamba_spatial.SSAMBASpatialDownstream(ckpt_path=ckpt, frozen=True, fill='none', input_mode='ipd', patch='16x16', n_stft_frames=NT, clip_seconds=T_SEC).to(dev).eval()
with torch.no_grad():
	_, e, h = wc(reim)
	Xs, _ = wc.stft_frontend(reim)
	e2 = wc.encoder._encode_with_mamba(Xs)[:, 1:].float().mean(1)
rel = ((e - e2).norm() / e.norm()).item()
print(f'[1] ipd16_sac loads strictly; wrapper vs manual pooled embedding rel. diff {rel:.3g}')
ok &= rel < 1e-5

m = SSAMBASpatialPretrain(150, 10.0, 1.0, 0.02, 0.613, 0.15, input_mode='ipd3').to(dev)
pe = m.encoder.v.patch_embed.proj.weight.shape
tgt = m.encoder.unfold(m.ipd(reim)).shape
print(f'[3] ipd3 model: patch embedding {tuple(pe)}, unfold patch dim {tgt[1]}, in_mean {tuple(m.in_mean.shape)}')
ok &= pe[1] == 3 and tgt[1] == 3 * 256 and m.in_mean.shape[1] == 3
print('ALL CHECKS PASS' if ok else 'CHECK FAILED')
sys.exit(0 if ok else 1)
