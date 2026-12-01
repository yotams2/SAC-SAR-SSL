"""
	Stage 2 of the unprivileged two-stage pilot (Yotam 2026-11-30; sac-ssamba SPRINT.md "Unprivileged joint encoders"):
	a spectral encoder trained next to the FROZEN stage-1 spatial encoder (ipd16_sac), through a shared decoder.
	No paired data, no RIRs, no dry speech: the data are the unpaired-4s v1 set (simu_pretrain.tar, as stage 1),
	same train (pretrain, first 50,000) / val (preval) split as stage 1.

	Spatial encoder (frozen, eval mode, no gradient; checked bit-identical against the checkpoint at every validation):
		ipd16_sac encoder_final.pth, input exactly as in its pretraining (shared SAR-SSL STFT Hann 512 / hop 256, / mean
		|L|; log|L|, ILD, cos / sin IPD, bins 1..256, its own channel statistics) -> 16 x 16 = 256 tokens, 16 time
		columns of 256 ms.
	Spectral encoder (new, trained): a fresh 24-layer SSAMBA (base, d 768, 16 x 16 patches, stride 16) with the ORIGINAL
		mono SSAMBA front end (sac-ssamba dataloader.py / pretrain/run_mask_patch_amba.sh): mid channel (L + R) / 2 of the
		raw clip, DC removed, torchaudio kaldi fbank (htk_compat, hanning window, 25 ms window, 10 ms shift, 128 mel bins,
		no dither, no energy), zero-padded to the token grid BEFORE normalising, normalised (x - mean) / (2 std) (mono's
		convention; the mean / std are this data's, computed at the start as the other trainers do; mono used AudioSet's
		-4.268 / 4.569). 4.112-s clip = 409 frames -> padded to 416 = 8 rows x 26 columns of 160 ms = 208 tokens.
	Objectives:
		own (spectral only): SSAMBA's native MPG + MPC (AMBAModel.mpg / mpc, cluster patch masking), mask 122 of 208
		     patches (= mono's 300 / 512 ratio); weight own_scale * (recon_lambda * MPG + classif_lambda * MPC).
		dec: a shared cross-attention decoder (SwapDecoder's architecture: 256 learned queries, one per 16 x 16 ipd16
		     patch of the clip; 4 pre-norm Transformer decoder layers, d 512) rebuilds the clip's standardised ipd16
		     (target = the spatial encoder's own standardised input; loss = mean of the 4 per-channel MSEs, IPD channels
		     weighted per bin by min(sqrt(|L||R|) / clip mean, 5), as in the joint runs) from the frozen spatial tokens
		     + the spectral tokens. To stop the decoder from copying the target out of the spatial tokens,
		     the spatial encoder sees the clip with --spat-mask-cols of its 16 time columns masked (joint_pretrain.
		     column_mask: spans of 1-3 columns, its own mask embedding), and the loss is taken on those masked columns
		     only (--dec-loss-cols masked; 'all' = every column). The visible-column loss is logged (dec_vis).
		     Weight dec_lambda (10, the joint runs' swap weight).
		hsic (S2b): debiased linear CKA (unbiased HSIC, swap_pretrain.SwapPretrain.debiased_cka, V2's code) between the
		     spectral encoder's pooled embedding (mean over its tokens, unmasked clip, with gradient) and the frozen
		     spatial encoder's pooled embedding (mean over its 256 tokens, unmasked clip): penalty hsic_lambda *
		     max(CKA, 0). CKA is computed and logged in every run (hsic_lambda 0 = S2a), so the two arms differ in that
		     weight only.
	Token-grid alignment in the decoder: the two encoders' grids differ (spectral columns of 160 ms, spatial columns of
		256 ms), so every memory token and every query gets a fixed sinusoidal embedding of its column's centre time in
		seconds (frame centres: spectral 12.5 ms + 10 ms * k, spatial 16 ms + 16 ms * k), added after the 768 -> 512
		projection, plus a learned stream embedding. Queries use the centre time of their target patch's column.
		CLS tokens are not passed to the decoder.
	Recipe (the joint runs' "new recipe"): AdamW 4e-4 (betas 0.95 / 0.999, wd 5e-8), bs 128, cosine schedule with 5 %
		linear warm-up to 0.01 x lr, gradient clipped at 3 x the running median norm (200 steps).
	Diagnostics: --grad-share-every N (and every --log-every step inside --grad-share-window) logs each weighted term's
		gradient norm share on the spectral encoder + the cosine with the rest, and r_hsic = |grad CKA| / |grad of the
		weighted dec term| on the spectral encoder (CKA unweighted): the S2b weight rule W = 0.5 / r_hsic.
		Validation (preval) logs the losses + the shuffle test: dec loss with the spatial (or spectral) tokens taken
		from another clip of the batch (rolled by one), per channel.
	Outputs in --exp-dir: latest.pth, log.jsonl, args.json, grad_norm.txt, spec_encoder_{epochN,best,final}.pth
		({'state_dict': AMBAModel weights, 'meta': front-end settings + stats}), stage2_{best,final}.pth (spectral encoder
		+ decoder; the spatial encoder by path + sha256).
	--spec-only (Yotam 2026-12-01, RQ3): the spectral encoder ALONE with its own SSAMBA objective (MPG + MPC, use
		--own-scale 1 for Pilot A's 10 x MPG + 1 x MPC); no spatial encoder, no decoder, no CKA. = Pilot A spectral
		(joint_pretrain.py --streams spec) with the mono-matching front end and SSAMBA's patch masking.
"""
import argparse
import collections
import hashlib
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common.utils_module as at_module  # noqa: E402
import joint_pretrain as jp  # noqa: E402
import ssamba_spatial  # noqa: E402
from ssamba_spatial_pretrain import (FS, NFFT, NT, T_SEC, WIN_LEN, WIN_SHIFT_RATIO, FRE_RANGE,  # noqa: E402
									 TarMicSigDataset, save_atomic)
from swap_pretrain import CH_NAMES, SwapPretrain  # noqa: E402

N_MELS = 128
FB_WIN, FB_HOP = 400, 160  # kaldi defaults at 16 kHz: 25 ms, 10 ms
CLIP_SAMPLES = int(round(T_SEC * FS))  # 65792
FB_FRAMES = 1 + (CLIP_SAMPLES - FB_WIN) // FB_HOP  # 409 (kaldi snip_edges)
SPEC_T = math.ceil(FB_FRAMES / 16) * 16  # 416
SPEC_ROWS, SPEC_COLS = N_MELS // 16, SPEC_T // 16  # 8 x 26
SPAT_ROWS, SPAT_COLS = 16, jp.N_COLS  # 16 x 16
SPAT_HOP_S = WIN_LEN * WIN_SHIFT_RATIO / FS  # 0.016


def kaldi_fbank_mid(sig):
	""" (B, nsample, 2) raw clip -> (B, 128, FB_FRAMES) log-mel of the mid channel, mono SSAMBA's exact call. """
	import torchaudio
	mid = 0.5 * (sig[..., 0] + sig[..., 1]).float()
	out = []
	with torch.autocast(device_type=mid.device.type, enabled=False):
		for w in mid:
			w = w - w.mean()
			fb = torchaudio.compliance.kaldi.fbank(w.unsqueeze(0), htk_compat=True, sample_frequency=FS, use_energy=False,
												   window_type='hanning', num_mel_bins=N_MELS, dither=0.0, frame_shift=10)
			out.append(fb.t())
	return torch.stack(out)


def spec_input_raw(sig):
	""" (B, nsample, 2) -> (B, 1, 128, SPEC_T) fbank zero-padded to the grid (before normalising, as mono) + #frames. """
	fb = kaldi_fbank_mid(sig)
	n = fb.shape[-1]
	return jp.fit_frames(fb, SPEC_T)[:, None], min(n, SPEC_T)


def time_embedding(t, d):
	""" fixed sinusoidal embedding of times t (seconds, any shape) -> (..., d); periods 20 ms .. ~20 s. """
	half = d // 2
	freqs = torch.exp(torch.linspace(math.log(2 * math.pi / 0.02), math.log(2 * math.pi / 20.0), half, device=t.device))
	a = t[..., None] * freqs
	return torch.cat([torch.sin(a), torch.cos(a)], dim=-1)


def col_centres():
	""" centre time (s) of each token column: spectral (26,), spatial (16,). """
	spec = torch.tensor([(16 * c + 7.5) * FB_HOP / FS + FB_WIN / 2 / FS for c in range(SPEC_COLS)])
	spat = torch.tensor([(16 * c + 7.5) * SPAT_HOP_S + WIN_LEN / 2 / FS for c in range(SPAT_COLS)])
	return spec, spat


class AlignedDecoder(nn.Module):
	""" SwapDecoder with a shared absolute-time embedding on memory tokens and queries (no CLS tokens). """
	def __init__(self, out_dim, d_enc=768, d=512, layers=4, heads=8):
		super().__init__()
		self.queries = nn.Parameter(torch.randn(1, SPAT_ROWS * SPAT_COLS, d) * 0.02)
		self.proj = nn.ModuleDict({k: nn.Linear(d_enc, d) for k in ('spec', 'spat')})
		self.stream_emb = nn.ParameterDict({k: nn.Parameter(torch.zeros(1, 1, d)) for k in ('spec', 'spat')})
		ts, ta = col_centres()
		# token order is frequency-major (row, col): repeat the column times over the rows
		self.register_buffer('t_spec', time_embedding(ts.repeat(SPEC_ROWS), d)[None])  # (1, 208, d)
		self.register_buffer('t_spat', time_embedding(ta.repeat(SPAT_ROWS), d)[None])  # (1, 256, d)
		layer = nn.TransformerDecoderLayer(d, heads, 4 * d, dropout=0.0, activation='gelu', batch_first=True, norm_first=True)
		self.dec = nn.TransformerDecoder(layer, layers)
		self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, out_dim)

	def forward(self, toks):
		""" toks: {'spec': (B, 208, 768), 'spat': (B, 256, 768)} (no CLS). """
		mem = torch.cat([self.proj['spec'](toks['spec'].float()) + self.stream_emb['spec'] + self.t_spec,
						 self.proj['spat'](toks['spat'].float()) + self.stream_emb['spat'] + self.t_spat], dim=1)
		q = self.queries.expand(mem.shape[0], -1, -1) + self.t_spat
		return self.head(self.norm(self.dec(q, mem)))


def sd_sha256(sd):
	h = hashlib.sha256()
	for k in sorted(sd):
		h.update(k.encode()); h.update(sd[k].detach().cpu().contiguous().numpy().tobytes())
	return h.hexdigest()


class Stage2(nn.Module):
	def __init__(self, spat_ckpt, spat_mask_cols, dec_loss_cols, spec_mask_patch, recon_lambda, classif_lambda,
				 dec_lambda, own_scale, hsic_lambda, use_checkpointing=True, spec_only=False):
		super().__init__()
		self.spec_only = spec_only
		assert not (spec_only and own_scale <= 0), 'spec-only needs the own objective (--own-scale > 0)'
		self.spat_mask_cols, self.dec_loss_cols, self.spec_mask_patch = spat_mask_cols, dec_loss_cols, spec_mask_patch
		self.recon_lambda, self.classif_lambda = recon_lambda, classif_lambda
		self.dec_lambda, self.own_scale, self.hsic_lambda = dec_lambda, own_scale, hsic_lambda
		# frozen spatial encoder: the downstream wrapper loads it strictly with its channel statistics
		if not spec_only:
			self._build_spat(spat_ckpt)
		self._build_spec(use_checkpointing)

	def _build_spat(self, spat_ckpt):
		ds = ssamba_spatial.SSAMBASpatialDownstream(ckpt_path=spat_ckpt, frozen=True, fill='none', input_mode='ipd',
													patch='16x16', n_stft_frames=NT, clip_seconds=T_SEC, use_checkpointing=False)
		assert ds.meta is not None and ds.n_frames == NT
		del ds.mlp_head
		self.spat_wrap = ds
		self.__dict__['spat'] = jp.Stream(ds.encoder, 4, SPAT_ROWS)  # not a submodule: the encoder is saved once (spat_wrap)
		for p in self.spat_wrap.parameters():
			p.requires_grad = False
		self.P = 16 * 16
		self.decoder = AlignedDecoder(out_dim=4 * self.P)

	def _build_spec(self, use_checkpointing):
		if ssamba_spatial.SAC_SSAMBA_SRC not in sys.path:
			sys.path.append(ssamba_spatial.SAC_SSAMBA_SRC)
		from models.both_models import AMBAModel
		cfg = {} if torch.cuda.is_available() else {'fused_add_norm': False}
		self.spec = AMBAModel(fshape=16, tshape=16, fstride=16, tstride=16, input_fdim=N_MELS, input_tdim=SPEC_T,
							  model_size='base', in_chans=1, pretrain_stage=True, vision_mamba_config=cfg)
		self.spec.use_checkpointing = self.spec.v.use_checkpointing = use_checkpointing
		assert self.spec.num_patches == SPEC_ROWS * SPEC_COLS, self.spec.num_patches
		self.register_buffer('spec_mean', torch.zeros(1))
		self.register_buffer('spec_std', torch.ones(1))

	def train(self, mode=True):
		super().train(mode)
		if not self.spec_only:
			self.spat_wrap.eval()  # frozen: always eval mode
		return self

	def trainable(self):
		return [p for n, p in self.named_parameters() if p.requires_grad]

	# ------------------------------------------------ inputs
	def spat_input(self, sig, stft_mod):
		stft_n = jp.shared_stft(stft_mod, sig)  # (B, 2, 257, nt), / mean |L|
		reim = torch.view_as_real(stft_n)[:, :, FRE_RANGE]
		X, _ = self.spat_wrap.stft_frontend(reim)  # standardised with the stage-1 statistics, (B, 4, 256, 256)
		mag = jp.fit_frames((stft_n[:, :, FRE_RANGE].abs().prod(dim=1)).sqrt()[:, None])
		w = (mag / mag.mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8)).clamp(max=5.0)
		return X, w

	def spec_input(self, sig):
		raw, _ = spec_input_raw(sig)
		return (raw - self.spec_mean) / (2.0 * self.spec_std)

	# ------------------------------------------------ encoders
	@torch.no_grad()
	def spat_tokens(self, X, cmask):
		st = self.spat
		h, r = st.embed(X, cmask), None
		for i in range(st.n_pairs):
			h, r = st.pair(i, h, r)
		return st.final(h, r).float()

	def patchify(self, X):
		return self.spat.enc.unfold(X).transpose(1, 2)  # (B, 256, 4 * 256), channel-major per patch

	def dec_losses(self, toks, tgt, w, colmask):
		""" colmask (B, 16) bool: columns that count (None = all). """
		pred = self.decoder(toks).float()
		T, W = self.patchify(tgt).float(), self.patchify(w).float()
		if colmask is None:
			m = torch.ones(T.shape[:2], device=T.device)
		else:
			m = colmask[:, None, :].expand(-1, SPAT_ROWS, -1).reshape(T.shape[0], -1).float()
		out = {}
		for c, name in enumerate(CH_NAMES):
			e = (pred[..., c * self.P:(c + 1) * self.P] - T[..., c * self.P:(c + 1) * self.P]) ** 2
			if c >= 2:
				e = e * W
			out[f'dec_{name}'] = (e.mean(-1) * m).sum() / m.sum().clamp_min(1)
		out['dec'] = sum(out[f'dec_{n}'] for n in CH_NAMES) / len(CH_NAMES)
		return out, pred

	def forward(self, sig, stft_mod, diag=False):
		B, dev = sig.shape[0], sig.device
		out, terms = {}, {}
		Xs = self.spec_input(sig)
		# own SSAMBA objective (native mpg / mpc, cluster patch masking)
		if self.own_scale > 0:
			out['spec_mpg'] = self.spec.mpg(Xs, mask_patch=self.spec_mask_patch, cluster=True)
			out['spec_acc'], out['spec_mpc'] = self.spec.mpc(Xs, mask_patch=self.spec_mask_patch, cluster=True)
			terms['mpg'] = self.own_scale * self.recon_lambda * out['spec_mpg']
			terms['mpc'] = self.own_scale * self.classif_lambda * out['spec_mpc']
		if self.spec_only:
			out['loss'] = sum(terms.values())
			self._terms = terms
			return out
		h_spec = self.spec._encode_with_mamba(Xs)[:, 1:]  # unmasked, with gradient
		# frozen spatial: masked columns for the decoder, unmasked for the pooled embedding
		Xa, w = self.spat_input(sig, stft_mod)
		cmask = jp.column_mask(B, self.spat_mask_cols, device=dev) if self.spat_mask_cols > 0 else None
		h_spat_m = self.spat_tokens(Xa, cmask)[:, 1:]
		h_spat_u = self.spat_tokens(Xa, None)[:, 1:] if cmask is not None else h_spat_m
		toks = {'spec': h_spec, 'spat': h_spat_m}
		loss_cols = cmask if (self.dec_loss_cols == 'masked' and cmask is not None) else None
		d, _ = self.dec_losses(toks, Xa, w, loss_cols)
		out.update(d)
		terms['dec'] = self.dec_lambda * d['dec']
		if cmask is not None:
			with torch.no_grad():
				dv, _ = self.dec_losses(toks, Xa, w, ~cmask)
			out['dec_vis'] = dv['dec']
		# CKA between the pooled embeddings (logged always; penalised with hsic_lambda > 0)
		e_spec, e_spat = h_spec.float().mean(dim=1), h_spat_u.float().mean(dim=1)
		out['cka'] = SwapPretrain.debiased_cka(e_spec, e_spat) if B >= 8 else torch.zeros((), device=dev)  # n(n-3) estimator
		out['emb_std_spec'] = e_spec.std(dim=0).mean().detach()
		if self.hsic_lambda > 0:
			terms['hsic'] = self.hsic_lambda * out['cka'].clamp_min(0)
		out['loss'] = sum(terms.values())
		self._terms = terms
		if diag:  # shuffle test: one stream from another clip of the batch (rolled by one)
			with torch.no_grad():
				for k in ('spat', 'spec'):
					t2 = dict(toks); t2[k] = toks[k].roll(1, dims=0)
					sh, _ = self.dec_losses(t2, Xa, w, loss_cols)
					out.update({f'{n}_shuf{k}': v for n, v in sh.items()})
		return out


def grad_share(model, out):
	""" Each weighted term's gradient on the spectral encoder: share |g_term| / |g_total|, cosine with the rest; and
		r_hsic = |grad CKA (unweighted)| / |grad of the weighted dec term| (the S2b weight rule). """
	P = [p for p in model.spec.parameters() if p.requires_grad]
	flat = lambda gs: torch.cat([(g if g is not None else torch.zeros_like(p)).flatten() for g, p in zip(gs, P)])
	gt = flat(torch.autograd.grad(out['loss'], P, retain_graph=True, allow_unused=True))
	res = {'gs_total_norm': float(gt.norm())}
	norms = {}
	for n, t in model._terms.items():
		g = flat(torch.autograd.grad(t, P, retain_graph=True, allow_unused=True))
		norms[n] = float(g.norm())
		rest = gt - g
		res[f'gs_{n}'] = float(g.norm() / gt.norm().clamp_min(1e-12))
		res[f'gs_{n}_cos_rest'] = float((g @ rest) / (g.norm() * rest.norm()).clamp_min(1e-12))
		res[f'gn_{n}'] = norms[n]
	gc = flat(torch.autograd.grad(out['cka'], P, retain_graph=True, allow_unused=True))
	res['gn_cka_unweighted'] = float(gc.norm())
	res['r_hsic'] = float(gc.norm()) / max(norms['dec'], 1e-12)
	return res


@torch.no_grad()
def evaluate(model, stft_mod, loader, device, seed=1234):
	model.eval()
	rng = (torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
		   np.random.get_state(), random.getstate())
	torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)  # same masks every evaluation
	tot, n = {}, 0
	for sig in loader:
		out = model(sig.to(device), stft_mod, diag=True)
		for k, v in out.items():
			tot[k] = tot.get(k, 0.0) + float(v) * sig.shape[0]
		n += sig.shape[0]
	torch.set_rng_state(rng[0])
	if torch.cuda.is_available():
		torch.cuda.set_rng_state_all(rng[1])
	np.random.set_state(rng[2]); random.setstate(rng[3])
	model.train()
	return {k: v / n for k, v in tot.items()}


@torch.no_grad()
def spec_stats(loader, device, nbatch=50):
	s, s2, n = 0.0, 0.0, 0
	for i, sig in enumerate(loader):
		if i >= nbatch:
			break
		fb = kaldi_fbank_mid(sig.to(device)).double()  # real frames only
		s, s2, n = s + fb.sum().item(), s2 + (fb ** 2).sum().item(), n + fb.numel()
	mean = s / n
	return mean, math.sqrt(max(s2 / n - mean ** 2, 1e-12))


def spec_checkpoint(model, args):
	meta = {'input': 'logmel_mid_kaldi10ms', 'n_mels': N_MELS, 'frame_length_ms': 25, 'frame_shift_ms': 10,
			'window': 'hanning', 'fbank': 'torchaudio kaldi.fbank htk_compat, use_energy False, dither 0, DC removed',
			'channel': 'mid (L + R) / 2 of the raw clip', 'pad': 'zero frames before normalising (mono SSAMBA)',
			'norm': '(x - in_mean) / (2 in_std)', 'n_frames': SPEC_T, 'patch': '16x16', 'fs': FS,
			'in_mean': float(model.spec_mean), 'in_std': float(model.spec_std),
			'trained_with': 'stage2_spec_only' if model.spec_only else 'stage2', 'args': vars(args)}
	return {'state_dict': {k: v.detach().cpu() for k, v in model.spec.state_dict().items()}, 'meta': meta}


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--tar', required=True, help='unpaired-4s v1: simu_pretrain.tar (pretrain / preval splits)')
	ap.add_argument('--exp-dir', required=True)
	ap.add_argument('--spat-ckpt', default=None, help='frozen stage-1 spatial encoder (ipd16_sac encoder_final.pth); required unless --spec-only')
	ap.add_argument('--spec-only', action='store_true', help='spectral encoder alone, own MPG + MPC only (RQ3, 12-01)')
	ap.add_argument('--num-train', type=int, default=50000, help='as stage 1')
	ap.add_argument('--num-val', type=int, default=None)
	ap.add_argument('--spat-mask-cols', type=int, default=7, help='masked spatial time columns of 16 (0 = unmasked)')
	ap.add_argument('--dec-loss-cols', choices=['masked', 'all'], default='masked')
	ap.add_argument('--spec-mask-patch', type=int, default=122, help='of 208 patches (mono SSAMBA 300 / 512)')
	ap.add_argument('--bs', type=int, default=128)
	ap.add_argument('--lr', type=float, default=4e-4)
	ap.add_argument('--nepoch', type=int, default=10)
	ap.add_argument('--recon-lambda', type=float, default=10.0)
	ap.add_argument('--classif-lambda', type=float, default=1.0)
	ap.add_argument('--dec-lambda', type=float, default=10.0)
	ap.add_argument('--own-scale', type=float, default=0.1)
	ap.add_argument('--hsic-lambda', type=float, default=0.0, help='S2b: weight of max(debiased CKA, 0) (0 = S2a)')
	ap.add_argument('--warmup-frac', type=float, default=0.05)
	ap.add_argument('--min-lr-ratio', type=float, default=0.01)
	ap.add_argument('--grad-clip-median-mult', type=float, default=3.0)
	ap.add_argument('--grad-clip-window', type=int, default=200)
	ap.add_argument('--grad-share-every', type=int, default=500)
	ap.add_argument('--grad-share-window', type=int, nargs=2, default=[0, 300],
					help='also log grad shares at every --log-every step in [lo, hi] (the S2b weight is read here)')
	ap.add_argument('--seed', type=int, default=1)
	ap.add_argument('--ckpt-every', type=int, default=200)
	ap.add_argument('--log-every', type=int, default=20)
	ap.add_argument('--max-steps', type=int, default=None)
	ap.add_argument('--num-workers', type=int, default=4)
	ap.add_argument('--snapshot-epochs', type=int, nargs='*', default=[2, 5])
	ap.add_argument('--device', default='cuda')
	args = ap.parse_args()
	if not args.spec_only and not args.spat_ckpt:
		ap.error('--spat-ckpt is required unless --spec-only')
	if args.spec_only:
		args.spat_ckpt = None
	os.makedirs(args.exp_dir, exist_ok=True)
	device = args.device
	torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)

	ds_train = TarMicSigDataset(args.tar, 'pretrain', args.num_train)
	ds_val = TarMicSigDataset(args.tar, 'preval', args.num_val)
	print(f'[data] train {len(ds_train)}, val {len(ds_val)}', flush=True)
	kw = dict(num_workers=args.num_workers, pin_memory=device == 'cuda', persistent_workers=args.num_workers > 0)
	val_loader = torch.utils.data.DataLoader(ds_val, batch_size=args.bs, shuffle=False, **kw)
	steps_per_epoch = len(ds_train) // args.bs

	stft_mod = at_module.STFT(win_len=WIN_LEN, win_shift_ratio=WIN_SHIFT_RATIO, nfft=NFFT).to(device)
	model = Stage2(args.spat_ckpt, args.spat_mask_cols, args.dec_loss_cols, args.spec_mask_patch, args.recon_lambda,
				   args.classif_lambda, args.dec_lambda, args.own_scale, args.hsic_lambda, spec_only=args.spec_only).to(device)
	n_par = {'spec': sum(p.numel() for p in model.spec.parameters()) / 1e6,
			 'trainable': sum(p.numel() for p in model.trainable()) / 1e6}
	if args.spec_only:
		spat_ref, spat_sha = {}, None
		args.grad_share_every, args.grad_share_window = 0, [-1, -1]  # grad shares need the dec / CKA terms
		print('[model] SPEC-ONLY: no spatial encoder, no decoder, no CKA; own objective only', flush=True)
	else:
		spat_ref = {k: v.detach().cpu().clone() for k, v in model.spat_wrap.state_dict().items()}
		spat_sha = sd_sha256(spat_ref)
		n_par.update({'decoder': sum(p.numel() for p in model.decoder.parameters()) / 1e6,
					  'spat_frozen': sum(p.numel() for p in model.spat_wrap.parameters()) / 1e6})
		assert not any(p.requires_grad for p in model.spat_wrap.parameters())
	print(f'[model] spatial (frozen) {args.spat_ckpt} sha256 {(spat_sha or "-")[:16]}; spectral grid {SPEC_ROWS}x{SPEC_COLS} '
		  f'({FB_FRAMES} real frames -> {SPEC_T}), mask {args.spec_mask_patch}; spatial mask {args.spat_mask_cols}/16 '
		  f'columns, dec loss on {args.dec_loss_cols}; dec x{args.dec_lambda}, own x{args.own_scale} (MPG {args.recon_lambda}, '
		  f'MPC {args.classif_lambda}), HSIC x{args.hsic_lambda}; params (M) { {k: round(v, 1) for k, v in n_par.items()} }',
		  flush=True)
	params = model.trainable()
	opt = torch.optim.AdamW(params, args.lr, weight_decay=5e-8, betas=(0.95, 0.999))
	n_sched = steps_per_epoch * args.nepoch
	total_steps = min(n_sched, args.max_steps) if args.max_steps else n_sched
	n_warm = max(1, int(round(args.warmup_frac * n_sched)))

	def lr_at(s):
		if s < n_warm:
			return (s + 1) / n_warm
		t = min(1.0, (s - n_warm) / max(1, n_sched - n_warm))
		return args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + np.cos(np.pi * t))
	sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
	print(f'[sched] {steps_per_epoch} steps / epoch, {n_sched} total, warm-up {n_warm} steps', flush=True)

	gn_window = collections.deque(maxlen=args.grad_clip_window)
	latest = os.path.join(args.exp_dir, 'latest.pth')
	step, best_val = 0, float('inf')
	if os.path.isfile(latest):
		st = torch.load(latest, map_location='cpu', weights_only=False)
		model.load_state_dict(st['model']); opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched'])
		step, best_val = st['step'], st['best_val']
		torch.set_rng_state(st['rng'][0]); np.random.set_state(st['rng'][1]); random.setstate(st['rng'][2])
		if st.get('cuda_rng') is not None and torch.cuda.is_available():
			torch.cuda.set_rng_state_all(st['cuda_rng'])
		gn_window.extend(st.get('gn_window', []))
		if not args.spec_only:
			assert sd_sha256(model.spat_wrap.state_dict()) == spat_sha
		print(f'[resume] step {step} = epoch {step // steps_per_epoch}', flush=True)
	else:
		stat_loader = torch.utils.data.DataLoader(ds_train, batch_size=args.bs, shuffle=True,
												  generator=torch.Generator().manual_seed(args.seed), num_workers=args.num_workers)
		m, s = spec_stats(stat_loader, device)
		model.spec_mean.fill_(m); model.spec_std.fill_(s)
		print(f'[stats] spectral fbank mean {m:.4f} std {s:.4f} (mono AudioSet stats -4.2677 / 4.5690)', flush=True)
	with open(os.path.join(args.exp_dir, 'args.json'), 'w') as f:
		json.dump({**vars(args), 'spat_sha256': spat_sha}, f, indent=1)

	def save_latest():
		save_atomic({'model': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(),
					 'step': step, 'best_val': best_val,
					 'rng': (torch.get_rng_state(), np.random.get_state(), random.getstate()),
					 'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
					 'gn_window': list(gn_window)}, latest)

	def save_encoder(tag):
		save_atomic(spec_checkpoint(model, args), os.path.join(args.exp_dir, f'spec_encoder_{tag}.pth'))
		if tag in ('best', 'final') and not args.spec_only:
			save_atomic({'spec': model.spec.state_dict(), 'decoder': model.decoder.state_dict(),
						 'spec_mean': float(model.spec_mean), 'spec_std': float(model.spec_std),
						 'spat_ckpt': args.spat_ckpt, 'spat_sha256': spat_sha, 'args': vars(args)},
						os.path.join(args.exp_dir, f'stage2_{tag}.pth'))

	def check_frozen(where):
		if args.spec_only:
			return
		now = model.spat_wrap.state_dict()
		same = all(torch.equal(now[k].detach().cpu(), spat_ref[k]) for k in spat_ref)
		nograd = all(p.grad is None for p in model.spat_wrap.parameters())
		rec = {'step': step, 'frozen_check': where, 'spat_bit_identical': same, 'spat_grads_none': nograd,
			   'spat_training_flag': model.spat_wrap.training}
		print(json.dumps(rec), flush=True); logf.write(json.dumps(rec) + '\n'); logf.flush()
		if not (same and nograd):
			raise RuntimeError(f'spatial encoder changed or received gradient ({where})')

	logf = open(os.path.join(args.exp_dir, 'log.jsonl'), 'a')
	gnf = open(os.path.join(args.exp_dir, 'grad_norm.txt'), 'a')
	model.train()
	t0, acc, gmax, gclip = time.time(), {}, 0.0, 0
	while step < total_steps:
		epoch, start_b = step // steps_per_epoch, step % steps_per_epoch
		perm = torch.randperm(len(ds_train), generator=torch.Generator().manual_seed(args.seed * 1000 + epoch))
		idx = perm[start_b * args.bs: steps_per_epoch * args.bs].tolist()
		loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds_train, idx), batch_size=args.bs, shuffle=False,
											 drop_last=True, num_workers=args.num_workers, pin_memory=device == 'cuda',
											 generator=torch.Generator().manual_seed(args.seed * 7919 + step))
		for sig in loader:
			out = model(sig.to(device, non_blocking=True), stft_mod)
			if not torch.isfinite(out['loss']):
				raise RuntimeError(f'non-finite loss at step {step}: { {k: float(v) for k, v in out.items()} }')
			lo, hi = args.grad_share_window
			if (args.grad_share_every and step % args.grad_share_every == 0) or (lo <= step <= hi and step % args.log_every == 0):
				gs = grad_share(model, out)
				rec = {'step': step, 'lr': opt.param_groups[0]['lr'], 'grad_share': gs}
				print(json.dumps(rec), flush=True); logf.write(json.dumps(rec) + '\n'); logf.flush()
			opt.zero_grad(set_to_none=True)
			out['loss'].backward()
			thr = args.grad_clip_median_mult * float(np.median(gn_window)) if (args.grad_clip_median_mult > 0 and len(gn_window) >= 20) else float('inf')
			gn = float(torch.nn.utils.clip_grad_norm_(params, thr))
			gn_window.append(gn)
			if not np.isfinite(gn):
				raise RuntimeError(f'non-finite gradient norm at step {step}')
			opt.step(); sched.step()
			step += 1
			gnf.write(f'{step}\t{gn:.5g}\n')
			out['grad_norm'] = gn
			gmax, gclip = max(gmax, gn), gclip + int(gn > thr)
			for k, v in out.items():
				acc[k] = acc.get(k, 0.0) + float(v)
			if step % args.log_every == 0:
				rec = {'step': step, 'epoch': step / steps_per_epoch, 'lr': opt.param_groups[0]['lr'],
					   's_per_step': (time.time() - t0) / args.log_every, **{k: v / args.log_every for k, v in acc.items()},
					   'grad_norm_max': gmax, 'grad_clip_frac': gclip / args.log_every, 'grad_clip_thr': thr}
				if step == args.log_every and torch.cuda.is_available():
					rec['max_mem_gb'] = torch.cuda.max_memory_allocated() / 1e9
				gnf.flush()
				print(json.dumps(rec), flush=True); logf.write(json.dumps(rec) + '\n'); logf.flush()
				acc, t0, gmax, gclip = {}, time.time(), 0.0, 0
			if step % steps_per_epoch == 0 or step == total_steps:
				val = evaluate(model, stft_mod, val_loader, device)
				rec = {'step': step, 'epoch': step / steps_per_epoch, 'val': val}
				print(json.dumps(rec), flush=True); logf.write(json.dumps(rec) + '\n'); logf.flush()
				check_frozen('val')
				ep = step // steps_per_epoch
				if step % steps_per_epoch == 0 and ep in args.snapshot_epochs:
					save_encoder(f'epoch{ep}')
				if val['loss'] < best_val:
					best_val = val['loss']
					save_encoder('best')
				save_latest()
			elif step % args.ckpt_every == 0:
				save_latest()
			if step >= total_steps:
				break
	check_frozen('end')
	save_encoder('final')
	save_latest()
	print(f'[done] {step} steps, best val loss {best_val:.4f}', flush=True)


if __name__ == '__main__':
	main()
