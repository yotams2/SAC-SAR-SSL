"""
	WavLM Base+ (microsoft/wavlm-base-plus, HF cache, offline) as a frozen upstream (reverse stage 2, Yotam 2026-12-01):
	(1) the room check: how much room information each pooled layer carries (run_downstream --upstream wavlm, lineareval);
	(2) the HSIC targets: per-clip pooled layer embeddings of the pretraining clips (precompute(), code/wavlm_pool.py).

	Input exactly as analysis/spectral_diag (extract_hf): the mid channel (L + R) / 2 raw waveform, no normalisation
	(wavlm-base-plus' extractor has do_normalize False), all hidden states; layer k of 13 (1-indexed: 1 = the CNN /
	embedding output, 13 = the last transformer layer) = hidden_states[k - 1], mean over frames.
	Spec string for run_downstream (--joint-ckpt): '[random:]L<k>[:resid=<npz>]'
	  random:  WavLM Base+ architecture, untrained (seed 0): the floor
	  resid:   the embedding minus its linear fit on the 5 SAC spatial cues of the same clip (coherence low / mid / high,
	           GCC-PHAT max, TDOA; ssamba_spatial_pretrain's SAC_FEATURES, from the same normalised STFT as ipd16_sac),
	           fit on the pretraining set by wavlm_pool.py (npz: B (6, 768) for [cues, 1], per layer).
	Head: LayerNorm + Linear, as every frozen spatial row.
"""
import os
import re

import numpy as np
import torch
import torch.nn as nn

MODEL_ID = 'microsoft/wavlm-base-plus'
os.environ.setdefault('HF_HUB_OFFLINE', '1')  # cached under $HF_HOME (sac-ssamba env.sh)


def load_wavlm(random_init=False):
	from transformers import WavLMConfig, WavLMModel
	if random_init:
		torch.manual_seed(0)
		return WavLMModel(WavLMConfig.from_pretrained(MODEL_ID))
	return WavLMModel.from_pretrained(MODEL_ID)


def parse_spec(spec):
	m = re.fullmatch(r'(random:)?L(\d+)(?::resid=(.+))?', spec)
	assert m, f'bad wavlm spec {spec!r}: [random:]L<k>[:resid=<npz>]'
	return bool(m.group(1)), int(m.group(2)), m.group(3)


@torch.no_grad()
def pooled_layers(model, wav, layers):
	""" wav (nb, nsample) mid channel -> {k: (nb, 768)} mean over frames of hidden_states[k - 1]. """
	o = model(input_values=wav.float(), output_hidden_states=True)
	return {k: o.hidden_states[k - 1].float().mean(1) for k in layers}


_STFT = None


@torch.no_grad()
def sac_cues(sig):
	""" sig (nb, nsample, 2) raw -> (nb, 5) SAC spatial cues, exactly as ssamba_spatial_pretrain's SAC branch. """
	global _STFT
	import common.utils_module as at_module
	from ssamba_spatial_pretrain import FS, NFFT, WIN_LEN, WIN_SHIFT_RATIO, SAC_FEATURES, stft_reim
	if _STFT is None or next(iter(_STFT.buffers()), torch.zeros(1)).device != sig.device:
		_STFT = at_module.STFT(win_len=WIN_LEN, win_shift_ratio=WIN_SHIFT_RATIO, nfft=NFFT).to(sig.device)
	_, reim = stft_reim(_STFT, sig.float())
	f = at_module.spatial_features_from_stft(torch.view_as_complex(reim.contiguous()), sample_rate=FS)
	return torch.stack([f[k].reshape(sig.shape[0]).float() for k in SAC_FEATURES], dim=1)


class WavLMSpatialDownstream(nn.Module):
	def __init__(self, spec, dlabel=1):
		super().__init__()
		self.random_init, self.layer, resid = parse_spec(spec)
		self.encoder = load_wavlm(self.random_init)
		for p in self.encoder.parameters():
			p.requires_grad = False
		self.B = None
		if resid:
			z = np.load(resid)
			self.register_buffer('B', torch.as_tensor(z[f'B_L{self.layer}']).float())  # (6, 768)
		D = self.encoder.config.hidden_size
		self.mlp_head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, dlabel))
		print(f'[wavlm] {spec}: layer {self.layer} of 13, random {self.random_init}, residual {resid}', flush=True)

	def train(self, mode=True):
		super().train(mode)
		self.encoder.eval()
		return self

	@torch.no_grad()
	def embed(self, x):
		""" x (nb, nsample, nch) raw waveform -> (nb, D). """
		e = pooled_layers(self.encoder, x[..., :2].float().mean(-1), [self.layer])[self.layer]
		if self.B is not None:
			c = sac_cues(x[..., :2])
			e = e - torch.cat([c, torch.ones_like(c[:, :1])], 1) @ self.B
		return e

	def forward(self, x):
		e = self.embed(x)
		return self.mlp_head(e), e, e[:, None]
