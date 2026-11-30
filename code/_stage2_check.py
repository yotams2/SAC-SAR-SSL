"""
	CPU/GPU checks for stage2_pretrain.py before the dry run (2026-11-30):
	1. the spectral front end equals mono SSAMBA's (sac-ssamba binaural_dataloader.wav2fbank on the mid channel,
	   un-normalised), on CPU and on the device;
	2. the frozen spatial path (Stage2.spat_tokens, unmasked, mean-pooled) equals the downstream / probe path
	   (SSAMBASpatialDownstream.forward's embedding) for the same clips, i.e. the stage-1 encoder gets its own input;
	3. the spatial encoder in Stage2 is bit-identical to the checkpoint file and has requires_grad False everywhere.
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common.utils_module as at_module  # noqa: E402
import ssamba_spatial  # noqa: E402
import stage2_pretrain as s2  # noqa: E402
from ssamba_spatial_pretrain import NFFT, WIN_LEN, WIN_SHIFT_RATIO, TarMicSigDataset, stft_reim, NT, T_SEC  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--tar', required=True)
ap.add_argument('--spat-ckpt', required=True)
ap.add_argument('--n', type=int, default=8)
args = ap.parse_args()
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
ok = True

ds = TarMicSigDataset(args.tar, 'preval', args.n)
sig = torch.stack([torch.as_tensor(ds[i]) for i in range(args.n)])  # (n, nsample, 2)
print('clips', tuple(sig.shape), 'peak', float(sig.abs().max()))

# 1. front end vs mono
sys.path.insert(0, os.path.join(ssamba_spatial.SAC_SSAMBA_SRC))
from binaural_dual_stream_sac.binaural_dataloader import wav2fbank  # noqa: E402
ref = []
for w in sig:
	mid = 0.5 * (w[:, 0] + w[:, 1])
	fb = wav2fbank(torch.stack([mid, mid]), 0.0, 0.5, num_mel_bins=128, target_length=1024)  # (x - 0) / (2 * 0.5) = raw
	ref.append(fb[0, :, :s2.FB_FRAMES])
ref = torch.stack(ref)
mine_cpu = s2.kaldi_fbank_mid(sig)
mine_dev = s2.kaldi_fbank_mid(sig.to(dev)).cpu()
d1, d2 = (mine_cpu - ref).abs().max().item(), (mine_dev - ref).abs().max().item()
print(f'[1] fbank frames {mine_cpu.shape[-1]} (expected {s2.FB_FRAMES}); max|mine_cpu - mono| {d1:.3g}, max|mine_{dev} - mono| {d2:.3g}; '
	  f'value range {float(ref.min()):.2f} .. {float(ref.max()):.2f}')
ok &= mine_cpu.shape[-1] == s2.FB_FRAMES and d1 < 1e-4 and d2 < 1e-2
raw, n = s2.spec_input_raw(sig)
print(f'    grid input {tuple(raw.shape)}, real frames {n}, padded frames all zero: {bool((raw[..., n:] == 0).all())}')

# 2 + 3. spatial path
model = s2.Stage2(args.spat_ckpt, 7, 'masked', 122, 10.0, 1.0, 10.0, 0.1, 0.0).to(dev).train()
stft_mod = at_module.STFT(win_len=WIN_LEN, win_shift_ratio=WIN_SHIFT_RATIO, nfft=NFFT).to(dev)
file_sd = ssamba_spatial.load_spatial_state_dict(args.spat_ckpt)
enc_sd = model.spat_wrap.encoder.state_dict()
same = all(torch.equal(enc_sd[k].cpu(), file_sd[k]) for k in file_sd) and set(enc_sd) == set(file_sd)
nograd = not any(p.requires_grad for p in model.spat_wrap.parameters())
print(f'[3] spatial encoder == checkpoint file: {same}; requires_grad False everywhere: {nograd}; eval mode after .train(): '
	  f'{not model.spat_wrap.encoder.training}; trainable params include no spatial tensor: '
	  f'{not any(p is q for p in model.trainable() for q in model.spat_wrap.parameters())}')
ok &= same and nograd and not model.spat_wrap.encoder.training
with torch.no_grad():
	Xa, _ = model.spat_input(sig.to(dev), stft_mod)
	e_mine = model.spat_tokens(Xa, None)[:, 1:].mean(dim=1)
	ref_ds = ssamba_spatial.SSAMBASpatialDownstream(ckpt_path=args.spat_ckpt, frozen=True, fill='none', input_mode='ipd',
													patch='16x16', n_stft_frames=NT, clip_seconds=T_SEC).to(dev).eval()
	_, reim = stft_reim(stft_mod, sig.to(dev))
	_, e_ref, _ = ref_ds(reim)
rel = ((e_mine - e_ref).norm() / e_ref.norm()).item()
print(f'[2] pooled spatial embedding, Stage2 path vs downstream wrapper: rel. diff {rel:.3g}')
ok &= rel < 1e-3
print('ALL CHECKS PASS' if ok else 'CHECK FAILED')
sys.exit(0 if ok else 1)
