""" Frozen stage-2 spectral encoder (stage2_pretrain.py, original mono SSAMBA front end) as the upstream of the SAR-SSL
spatial tasks (run_downstream.py --upstream stage2spec --joint-ckpt <spec_encoder_*.pth | random:<template ckpt>>):
the leakage probe (room / direction information in the spectral encoder). Raw waveform in (WaveLearner), so the input
is exactly the pretraining one: mid channel, DC removed, kaldi fbank 25 ms / 10 ms / 128 mel, zero frames up to the
416-frame grid, (x - mean) / (2 std) with the checkpoint's statistics. Tokens over real columns (ceil(frames / 16))
are mean-pooled (all 8 rows), LayerNorm + Linear head, as the other frozen upstreams. Lineareval only.
"""
import math
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ssamba_spatial  # noqa: E402
import stage2_pretrain as s2  # noqa: E402


def load_stage2_spec(ckpt):
	""" -> (AMBAModel, mean, std). ckpt = spec_encoder_*.pth, or 'random:<spec_encoder_*.pth>' (untrained encoder,
		seed 0, with that checkpoint's input statistics). """
	if ssamba_spatial.SAC_SSAMBA_SRC not in sys.path:
		sys.path.append(ssamba_spatial.SAC_SSAMBA_SRC)
	from models.both_models import AMBAModel
	torch.manual_seed(0)
	cfg = {} if torch.cuda.is_available() else {'fused_add_norm': False}
	enc = AMBAModel(fshape=16, tshape=16, fstride=16, tstride=16, input_fdim=s2.N_MELS, input_tdim=s2.SPEC_T,
					model_size='base', in_chans=1, pretrain_stage=True, vision_mamba_config=cfg)
	random_init = ckpt.startswith('random:')
	ck = torch.load(ckpt[len('random:'):] if random_init else ckpt, map_location='cpu', weights_only=False)
	assert ck['meta']['input'] == 'logmel_mid_kaldi10ms', ck['meta']['input']
	if not random_init:
		enc.load_state_dict(ck['state_dict'], strict=True)
	return enc, float(ck['meta']['in_mean']), float(ck['meta']['in_std'])


class Stage2SpecDownstream(nn.Module):
	def __init__(self, ckpt, dlabel=1):
		super().__init__()
		self.encoder, self.mean, self.std = load_stage2_spec(ckpt)
		for p in self.encoder.parameters():
			p.requires_grad = False
		D = self.encoder.original_embedding_dim
		self.mlp_head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, dlabel))
		print(f'[stage2spec] {ckpt}: mean {self.mean:.4f} std {self.std:.4f}', flush=True)

	def train(self, mode=True):
		super().train(mode)
		self.encoder.eval()
		return self

	@torch.no_grad()
	def embed(self, x):
		""" x (nb, nsample, nch) raw waveform -> (nb, D). """
		raw, n = s2.spec_input_raw(x[..., :2].float())
		X = (raw - self.mean) / (2.0 * self.std)
		h = self.encoder._encode_with_mamba(X)[:, 1:].float()
		ntr = min(s2.SPEC_COLS, math.ceil(n / 16))
		return h.reshape(h.shape[0], s2.SPEC_ROWS, s2.SPEC_COLS, -1)[:, :, :ntr].mean(dim=(1, 2))

	def forward(self, x):
		embed = self.embed(x)
		return self.mlp_head(embed), embed, None
