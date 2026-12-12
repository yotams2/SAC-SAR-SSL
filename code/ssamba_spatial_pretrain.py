"""
	Pretraining of the spatial SSAMBA encoder on the SAR-SSL simulated pretraining set (MicSig/simu, WSJ0 sources).

	Single encoder, the "ipd16" input that won the random-init probe (job 23594658):
		SAR-SSL's STFT (STFTLearner: Hann 512, hop 256, divided by the mean |STFT| of mic 0, bins 1..256), turned into
		(log|L|, ILD, cos IPD, sin IPD) by ssamba_spatial.SSAMBASpatialDownstream.stft_frontend, 16x16 patches,
		256 x 256 per 4.112-s clip = 256 tokens. Each channel is then standardised with dataset statistics computed
		at the start of the run and saved in every checkpoint (the downstream wrapper applies the same ones).
	Objective (SSAMBA's own, as in sac-ssamba mono pretraining):
		recon_lambda * mpg + classif_lambda * mpc   (masked patch generation / classification, cluster masking)
		+ sac_lambda * SAC on the unmasked encoding (mean over patch tokens -> Linear-BN-ReLU-Linear(128)).
	SAC is the Interspeech one, computed with SAC-SAR-SSL's own code: the 5 spatial features (coherence low/mid/high,
	GCC-PHAT max, TDOA) from common.utils_module.spatial_features_from_stft on the same normalised STFT,
	z-norm with stats from calculate_feature_stats (50 batches), loss model.SARSSL._calc_single_feat_sim_loss.

	Data are read straight out of one uncompressed tar (scripts/stage_simu_pretrain.sbatch): /scratch200 is out of
	inodes, so the ~112k files are never unpacked. An index of member offsets is cached next to the tar.

	Resumable: latest.pth (full state) every --ckpt-every steps and at each epoch end; a requeued job continues from it.
	Outputs in --exp-dir: latest.pth, encoder_epoch<N>.pth (--snapshot-epochs), best_encoder.pth (lowest val loss), encoder_final.pth,
	log.jsonl. Encoder checkpoints hold {'state_dict': spatial-encoder weights with the prefix that
	ssamba_spatial.load_spatial_state_dict expects, 'meta': input settings + channel statistics}.

	Reverse stage 2 (Yotam 2026-12-01; results/analysis/reverse_stage2): --init-encoder <encoder_*.pth> starts from a
	pretrained encoder (weights incl. the MPG / MPC heads, and its input statistics; the SAC head is re-initialised and
	its cue statistics recomputed exactly as at a fresh start). --hsic-targets <dir> --hsic-layers 5,13 [--hsic-resid]
	--hsic-lambda W adds W * sum_L max(debiased linear CKA(e, t_L), 0), e = the mean over patch tokens of the UNMASKED
	pass (the SAC branch's h, = the probes' readout), t_L = the precomputed WavLM Base+ pooled layer L of the same clip
	(code/wavlm_pool.py; rows indexed like the dataset). Masking never touches the CKA term. CKA terms are logged
	(cka_L<k>) even at W = 0. --hsic-rule-batches N: measure the weight rule on the init model and exit (no training):
	r = |grad sum CKA| / |grad recon_lambda * MPG| on the encoder over N batches, W = 0.5 / median r; plus the
	full-val debiased CKA of the init model (hsic_rule.json).

	rs2seg (Yotam 2026-12-02 12:45): --seg-targets <dir> [--seg-layer 13] --seg-lambda W_s adds W_s * max(dCKA_seg, 0):
	units = the encoder's 16 time columns (256 ms; mean over the 16 frequency rows of the UNMASKED pass's tokens) vs
	WavLM L13 mean-pooled over the same, time-aligned window (code/wavlm_seg_pool.py); each segment centred by its own
	clip's mean in both models (within-clip content, not speaker / room); debiased linear CKA over all B x 16 segments
	(feature-space form, debiased_cka_feat, = SwapPretrain.debiased_cka). Logged as cka_seg (+ cka_full_seg per epoch)
	even at W_s = 0. The rule mode also measures r_seg = |grad cka_seg| / |grad recon_lambda * MPG|, seg_lambda = 0.5 /
	median r_seg. Without --seg-targets nothing changes.

	rs2segW (Yotam 2026-12-02 13:55): --seg-penalty ridge replaces the segment CKA (still logged) by a scale-invariant
	split-batch ridge R²: the batch's clips in halves A / B; X = encoder columns (within-clip centred), Y = WavLM L13
	columns (within-clip centred, each dim / its train std, seg_target_std); W_A = (X_AᵀX_A + α_A I)⁻¹ X_AᵀY_A with
	α_A = c · tr(X_AᵀX_A) / d (--seg-ridge-c, default 0.1, fixed); R²_B = 1 − ‖Y_B − X_B W_A‖² / ‖Y_B‖², and A <-> B;
	penalty = max(mean, 0) (logged r2_seg); gradient through X in fit and evaluation. Held-out segment R² (ridge fit on
	1,024 fixed training clips, read on the val loader, same c; uniform over WavLM dims and train-variance-weighted) is
	logged per epoch in ridge mode and every --seg-r2-every steps (RNG state preserved).
"""

import collections
import argparse
import io
import json
import math
import os
import random
import sys
import tarfile
import time
from types import SimpleNamespace

import numpy as np
import soundfile
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common.utils_module as at_module  # noqa: E402
import ssamba_spatial  # noqa: E402

FS = 16000
WIN_LEN, NFFT, WIN_SHIFT_RATIO = 512, 512, 0.5
FRE_RANGE = range(1, NFFT // 2 + 1)  # STFTLearner with fre_used_ratio=1
T_SEC = 4.112
NT = int((T_SEC * FS - WIN_LEN * (1 - WIN_SHIFT_RATIO)) / (WIN_LEN * WIN_SHIFT_RATIO))  # 256, as in run_pretrain.py
SAC_FEATURES = ['coherence_low', 'coherence_mid', 'coherence_high', 'gcc_phat_max', 'tdoa']


# ---------------------------------------------------------------- data
def tar_index(tar_path):
	""" {member name: (data offset, size)} for every .wav in the tar, cached as <tar>.index.json. """
	cache = tar_path + '.index.json'
	if os.path.isfile(cache) and os.path.getmtime(cache) >= os.path.getmtime(tar_path):
		with open(cache) as f:
			return {k: tuple(v) for k, v in json.load(f).items()}
	t0 = time.time()
	idx = {}
	with tarfile.open(tar_path, 'r:') as tf:
		for m in tf:
			if m.isfile() and m.name.endswith('.wav'):
				idx[m.name] = (m.offset_data, m.size)
	tmp = cache + f'.tmp{os.getpid()}'
	with open(tmp, 'w') as f:
		json.dump(idx, f)
	os.replace(tmp, cache)
	print(f'[data] indexed {len(idx)} wav in {tar_path} ({time.time() - t0:.0f} s)', flush=True)
	return idx


class IndexedDataset(torch.utils.data.Dataset):
	def __init__(self, ds):
		self.ds = ds

	def __len__(self):
		return len(self.ds)

	def __getitem__(self, i):
		return self.ds[i], i


def debiased_cka_feat(x, y):
	""" Debiased linear CKA (unbiased HSIC, Song et al. 2012) in feature space: identical to SwapPretrain.debiased_cka
		but O(n d^2) instead of O(n^2), so it scales to all segments of the val split. x (n, d1), y (n, d2). """
	def hsic(a, b, ab_cross):
		n = a.shape[0]
		ka, kb = (a * a).sum(1), (b * b).sum(1)  # Gram diagonals
		tr = ab_cross - (ka * kb).sum()  # sum_{i != j} K_ij L_ij
		sa, sb = a.sum(0), b.sum(0)
		Ka1, Kb1 = a @ sa - ka, b @ sb - kb  # row sums of the zero-diagonal Grams
		t = tr + Ka1.sum() * Kb1.sum() / ((n - 1) * (n - 2)) - 2.0 / (n - 2) * (Ka1 * Kb1).sum()
		return t / (n * (n - 3))
	x, y = x.double(), y.double()  # the debiasing subtracts large near-equal terms: fp64 (2048 x 768: cheap)
	xy = hsic(x, y, (x.T @ y).pow(2).sum())
	xx = hsic(x, x, (x.T @ x).pow(2).sum())
	yy = hsic(y, y, (y.T @ y).pow(2).sum())
	return (xy / (xx * yy).clamp_min(1e-12).sqrt()).float()


def seg_columns(h, centre=True):
	""" encoder tokens (B, 1 + 256, D), CLS first, frequency-major 16 x 16 -> (B, 16 time columns, D), mean over the
		16 frequency rows; centred by the clip's own column mean. """
	c = h[:, 1:].float().view(h.shape[0], 16, 16, h.shape[-1]).mean(1)
	return c - c.mean(1, keepdim=True) if centre else c


def seg_target_std(seg_dir, layer=13, chunk=2000):
	""" per-dim std of the within-clip-centred WavLM column features over ALL training clips (cached .npy). """
	path = os.path.join(seg_dir, f'wavlm_seg_pretrain_L{layer}_cstd.npy')
	if not os.path.isfile(path):
		a = np.load(os.path.join(seg_dir, f'wavlm_seg_pretrain_L{layer}.npy'), mmap_mode='r')
		s2, n = np.zeros(a.shape[-1]), 0
		for i in range(0, a.shape[0], chunk):
			c = a[i:i + chunk].astype(np.float64)
			c -= c.mean(1, keepdims=True)
			s2 += (c ** 2).sum((0, 1)); n += c.shape[0] * c.shape[1]
		sd = np.sqrt(s2 / n).astype(np.float32)
		np.save(path + '.tmp.npy', sd); os.replace(path + '.tmp.npy', path)
	return np.load(path)


def ridge_fit(Xa, Ya, c):
	""" W = (XᵀX + α I)⁻¹ XᵀY, α = c · tr(XᵀX) / d (scale-invariant), fp64. """
	Xa, Ya = Xa.double(), Ya.double()
	G = Xa.T @ Xa
	alpha = c * torch.diagonal(G).sum() / G.shape[0]
	return torch.linalg.solve(G + alpha * torch.eye(G.shape[0], device=G.device, dtype=G.dtype), Xa.T @ Ya)


def split_ridge_r2(X, Y, c):
	""" X (B, 16, D) encoder columns, Y (B, 16, 768) standardised targets, both within-clip centred: mean of the two
		split-half held-out R² (fit on one half of the clips, read on the other). Differentiable in X. """
	h = X.shape[0] // 2
	f = lambda t: t.reshape(-1, t.shape[-1]).double()
	Xa, Xb, Ya, Yb = f(X[:h]), f(X[h:2 * h]), f(Y[:h]), f(Y[h:2 * h])
	rb = 1 - ((Yb - Xb @ ridge_fit(Xa, Ya, c)) ** 2).sum() / (Yb ** 2).sum()
	ra = 1 - ((Ya - Xa @ ridge_fit(Xb, Yb, c)) ** 2).sum() / (Ya ** 2).sum()
	return (0.5 * (ra + rb)).float()


def r2_scores(Y, P, var_w):
	""" held-out R² per target dim (SST around 0 = the train mean of centred / standardised targets): uniform mean and
		weighted by var_w (the raw train variance of each dim). """
	r2 = 1 - ((Y - P) ** 2).sum(0) / (Y ** 2).sum(0).clamp_min(1e-12)
	return float(r2.mean()), float((r2 * var_w).sum() / var_w.sum())


class HSICTargets:
	""" precomputed WavLM pooled layers (wavlm_pool.py) of one split: rows = dataset indices.
		seg_layer: also the column-pooled layer (wavlm_seg_pool.py), returned under key 'seg', (b, 16, 768), centred per clip. """
	def __init__(self, d, split, layers, resid, n, seg_dir=None, seg_layer=13):
		suf = '_resid' if resid else ''
		self.t = {L: np.load(os.path.join(d, f'wavlm_{split}_L{L}{suf}.npy'), mmap_mode='r') for L in layers}
		for L, a in self.t.items():
			assert a.shape[0] >= n and a.shape[1] == 768, (L, a.shape, n)
		self.seg = np.load(os.path.join(seg_dir, f'wavlm_seg_{split}_L{seg_layer}.npy'), mmap_mode='r') if seg_dir else None
		if self.seg is not None:
			assert self.seg.shape[0] >= n and self.seg.shape[1:] == (16, 768), (self.seg.shape, n)

	def get(self, idx, device):
		ii = idx.numpy() if torch.is_tensor(idx) else np.asarray(idx)
		out = {L: torch.as_tensor(np.asarray(a[ii]), dtype=torch.float32, device=device) for L, a in self.t.items()}
		if self.seg is not None:
			s = torch.as_tensor(np.asarray(self.seg[ii]), dtype=torch.float32, device=device)
			out['seg'] = s - s.mean(1, keepdim=True)
		return out


class TarMicSigDataset(torch.utils.data.Dataset):
	""" FixMicSigDataset (load_anno=False) over one split of the tar: returns the (nsample, nch) float32 signal. """
	def __init__(self, tar_path, split, dataset_sz=None):
		idx = tar_index(tar_path)
		names = [n for n in idx if n.startswith(split + '/') and not n.endswith('_dp.wav')]
		names.sort(key=lambda n: int(os.path.basename(n)[:-4]))
		if dataset_sz is not None:
			names = names[:dataset_sz]
		if not names:
			raise RuntimeError(f'no {split}/*.wav in {tar_path}')
		self.tar_path, self.items, self.names = tar_path, [idx[n] for n in names], names
		self._fh = None  # one handle per worker process, opened lazily

	def __len__(self):
		return len(self.items)

	def __getitem__(self, i):
		if self._fh is None:
			self._fh = open(self.tar_path, 'rb')
		off, size = self.items[i]
		self._fh.seek(off)
		sig, fs = soundfile.read(io.BytesIO(self._fh.read(size)), dtype='float32')
		assert fs == FS, f'fs {fs}'
		return sig


def stft_reim(stft_mod, sig, eps=1e-6):
	""" STFTLearner.data_preprocess for 2 mics: (nb, nsample, 2) -> raw STFT (nb, 2, 257, nt) and the normalised,
		band-limited (nb, 2, 256, nt, 2) that SAR-SSL models (and the downstream wrapper) receive.
	"""
	stft = stft_mod(signal=sig).permute(0, 3, 1, 2)  # (nb, nch, nf, nt)
	mag = torch.abs(stft[:, 0:1])
	mean_value = mag.reshape(mag.shape[0], -1).mean(dim=1)[:, None, None, None]
	stft_n = stft / (mean_value + eps)
	reim = torch.view_as_real(stft_n)[:, :, FRE_RANGE]  # (nb, 2, 256, nt, 2)
	return stft, reim


# ---------------------------------------------------------------- model
class SSAMBASpatialPretrain(nn.Module):
	def __init__(self, mask_patch, recon_lambda, classif_lambda, sac_lambda, sac_sigma, sac_temp, use_checkpointing=True,
				 input_mode='ipd', hsic_layers=(), hsic_lambda=0.0, seg_lambda=0.0, seg_penalty='cka', seg_ridge_c=0.1):
		super().__init__()
		# Same module the downstream uses, so the input path is identical; only its encoder and frontend are used.
		self.ds = ssamba_spatial.SSAMBASpatialDownstream(
			ckpt_path=None, fill='none', input_mode=input_mode, patch='16x16', n_stft_frames=NT,
			clip_seconds=T_SEC, use_checkpointing=use_checkpointing)
		self.encoder = self.ds.encoder
		for name, p in self.encoder.named_parameters():
			if name.split('.')[0] in ['cpredlayer', 'gpredlayer', 'mask_embed']:
				p.requires_grad = True  # the wrapper freezes the pretraining heads; here they train
			# (p_input_fdim / p_input_tdim are integer Parameters with requires_grad=False: leave them alone)
		del self.ds.mlp_head
		D = self.encoder.original_embedding_dim
		self.input_mode, nch = input_mode, self.ds.n_chans
		self.register_buffer('in_mean', torch.zeros(1, nch, 1, 1))
		self.register_buffer('in_std', torch.ones(1, nch, 1, 1))
		self.mask_patch, self.recon_lambda, self.classif_lambda = mask_patch, recon_lambda, classif_lambda
		self.sac_lambda, self.sac_sigma, self.sac_temp = sac_lambda, sac_sigma, sac_temp
		self.feat_sim_proj = nn.Sequential(nn.Linear(D, D), nn.BatchNorm1d(D), nn.ReLU(), nn.Linear(D, 128)) if sac_lambda > 0 else None
		self.feature_stats = {}
		self.hsic_layers, self.hsic_lambda = tuple(hsic_layers), hsic_lambda
		self.seg_lambda, self.seg_penalty, self.seg_ridge_c = seg_lambda, seg_penalty, seg_ridge_c
		self.seg_sd = None  # ridge mode: per-dim std of the centred targets (plain attribute: not in the state dict)
		self.normalization_mode, self.factorized_sac = 'z_norm', False  # read by SARSSL._calc_single_feat_sim_loss

	def ipd(self, reim):
		X, _ = self.ds.stft_frontend(reim)  # (nb, 4 or 3 (ipd3), 256, 256)
		return X

	def pooled(self, X):
		return self.encoder._encode_with_mamba(X)[:, 1:].mean(dim=1)

	def forward(self, reim, targets=None, sac_feats=None):
		X = (self.ipd(reim) - self.in_mean) / self.in_std
		out = {}
		loss = X.new_zeros(())
		if self.recon_lambda > 0:
			out['mpg'] = self.encoder.mpg(X, mask_patch=self.mask_patch, cluster=True)
			loss = loss + self.recon_lambda * out['mpg']
		if self.classif_lambda > 0:
			out['acc'], out['mpc'] = self.encoder.mpc(X, mask_patch=self.mask_patch, cluster=True)
			loss = loss + self.classif_lambda * out['mpc']
		h = None
		if self.sac_lambda > 0:
			import model as at_model
			h = self.encoder._encode_with_mamba(X)
			z_proj = self.feat_sim_proj(h[:, 1:].mean(dim=1))
			if sac_feats is not None:  # --sac-shuffle-seed: another clip's cues (fixed dataset-level permutation)
				feats = sac_feats
			else:
				with torch.no_grad():
					feats = at_module.spatial_features_from_stft(torch.view_as_complex(reim.contiguous()), sample_rate=FS)
			out['sac'], _ = at_model.SARSSL._calc_single_feat_sim_loss(
				self, z_proj, feats, SAC_FEATURES, self.sac_temp, self.sac_sigma, 1e-8, False)
			loss = loss + self.sac_lambda * out['sac']
		if self.hsic_layers and targets is not None:
			from swap_pretrain import SwapPretrain
			if h is None:
				h = self.encoder._encode_with_mamba(X)
			e = h[:, 1:].mean(dim=1).float()
			tot = X.new_zeros(()).float()
			for L in self.hsic_layers:
				c = SwapPretrain.debiased_cka(e, targets[L])
				out[f'cka_L{L}'] = c
				tot = tot + c.clamp_min(0)
			out['cka'] = tot
			if self.hsic_lambda > 0:
				loss = loss + self.hsic_lambda * tot
			if 'seg' in targets:
				Xs = seg_columns(h)
				cs = debiased_cka_feat(Xs.reshape(-1, h.shape[-1]), targets['seg'].reshape(-1, targets['seg'].shape[-1]))
				out['cka_seg'] = cs
				pen = cs
				if self.seg_penalty == 'ridge':
					pen = out['r2_seg'] = split_ridge_r2(Xs, targets['seg'] / self.seg_sd, self.seg_ridge_c)
				out['seg_pen'] = pen
				if self.seg_lambda > 0:
					loss = loss + self.seg_lambda * pen.clamp_min(0)
		out['loss'] = loss
		return out

	def encoder_checkpoint(self, args):
		sd = {ssamba_spatial.SPATIAL_PREFIX + k: v.detach().cpu() for k, v in self.encoder.state_dict().items()}
		meta = {'input': self.input_mode, 'patch': '16x16', 'n_frames': NT, 'n_freq': 256,
				'in_mean': self.in_mean.flatten().tolist(), 'in_std': self.in_std.flatten().tolist(),
				'args': vars(args)}
		return {'state_dict': sd, 'meta': meta}


def grad_share(model, reim, sac_feats=None):
	""" RealMAN λ check (Yotam 12-09 ~17:15): each weighted loss term's share of the ENCODER gradient, |g_term| / |g_total|,
		and cos(g_term, g_total - g_term). One forward + backward per term on the same batch with the same RNG state (same
		masks), so it works with reentrant checkpointing; grads are zeroed afterwards. Diagnostic only (default off). """
	P = [p for p in model.encoder.parameters() if p.requires_grad]
	cpu, cuda = torch.get_rng_state(), (torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
	w = {'loss': 1.0, 'mpg': model.recon_lambda, 'mpc': model.classif_lambda, 'sac': model.sac_lambda}
	G, raw = {}, {}
	for k, wk in w.items():
		if wk <= 0:
			continue
		torch.set_rng_state(cpu)
		if cuda is not None:
			torch.cuda.set_rng_state_all(cuda)
		for q in model.parameters():
			q.grad = None
		out = model(reim, sac_feats=sac_feats)
		t = out['loss'] if k == 'loss' else wk * out[k]
		raw[k] = float(out[k])
		t.backward()
		G[k] = torch.cat([(q.grad if q.grad is not None else torch.zeros_like(q)).flatten() for q in P])
	for q in model.parameters():
		q.grad = None
	gt = G['loss']
	res = {'gs_total_norm': float(gt.norm())}
	for k in G:
		if k == 'loss':
			continue
		rest = gt - G[k]
		res[f'gs_{k}'] = float(G[k].norm() / gt.norm().clamp_min(1e-12))
		res[f'gs_{k}_cos_rest'] = float((G[k] @ rest) / (G[k].norm() * rest.norm()).clamp_min(1e-12))
		res[f'gs_{k}_raw_loss'] = raw[k]
	res['gs_sum_check'] = float((sum(G[k] for k in G if k != 'loss') - gt).norm() / gt.norm().clamp_min(1e-12))  # ~0 if terms add up
	return res


# ---------------------------------------------------------------- stats
@torch.no_grad()
def input_stats(model, stft_mod, loader, device, nbatch=50):
	s = torch.zeros(model.in_mean.shape[1], device=device, dtype=torch.float64)
	s2, n = torch.zeros_like(s), 0
	for i, sig in enumerate(loader):
		if i >= nbatch:
			break
		_, reim = stft_reim(stft_mod, sig.to(device))
		X = model.ipd(reim).double()
		s += X.sum(dim=(0, 2, 3)); s2 += (X ** 2).sum(dim=(0, 2, 3)); n += X[:, 0].numel()
	mean = s / n
	std = (s2 / n - mean ** 2).clamp_min(1e-12).sqrt()
	return mean.float(), std.float()


@torch.no_grad()
def sac_feature_stats(stft_mod, loader, device, nbatch=50):
	""" run_pretrain.calculate_feature_stats: raw (unnormalised, all-bin) STFT, max_ipd_freq 1500, 50 batches. """
	coll = {}
	for i, sig in enumerate(loader):
		if i >= nbatch:
			break
		stft, _ = stft_reim(stft_mod, sig.to(device))
		feats = at_module.spatial_features_from_stft(stft, FS, max_ipd_freq=1500.0)
		for k, v in feats.items():
			if isinstance(v, torch.Tensor) and v.dim() == 1 and not torch.is_complex(v):
				coll.setdefault(k, []).append(v)
	stats = {}
	for k, vs in coll.items():
		v = torch.cat(vs)
		stats[k] = {'mean': v.mean().item(), 'std': v.std().item()}
	return stats


# ---------------------------------------------------------------- train
def save_atomic(obj, path):
	tmp = path + '.tmp'
	torch.save(obj, tmp)
	os.replace(tmp, path)


@torch.no_grad()
def full_val_cka(model, stft_mod, loader, device, targets):
	""" debiased CKA over the whole val split (unmasked pooled embedding vs each target layer), eval mode. """
	from swap_pretrain import SwapPretrain
	model.eval()
	E, S, I = [], [], []
	for sig, idx in loader:
		_, reim = stft_reim(stft_mod, sig.to(device))
		X = (model.ipd(reim) - model.in_mean) / model.in_std
		h = model.encoder._encode_with_mamba(X)
		E.append(h[:, 1:].mean(dim=1).float()); I.append(idx)
		if targets.seg is not None:
			S.append(seg_columns(h))
	E = torch.cat(E); t = targets.get(torch.cat(I), device)
	model.train()
	out = {f'cka_full_L{L}': float(SwapPretrain.debiased_cka(E, v)) for L, v in t.items() if L != 'seg'}
	if S:
		S = torch.cat(S)
		out['cka_full_seg'] = float(debiased_cka_feat(S.reshape(-1, S.shape[-1]).double(), t['seg'].reshape(-1, 768).double()))
	return out


@torch.no_grad()
def encode_feats(model, stft_mod, loader, device):
	""" eval-mode unmasked encoding of every clip of an IndexedDataset loader: (seg columns (N, 16, D) within-clip centred,
		clip-pooled (N, D), dataset indices). """
	S, E, I = [], [], []
	for sig, idx in loader:
		_, reim = stft_reim(stft_mod, sig.to(device))
		X = (model.ipd(reim) - model.in_mean) / model.in_std
		h = model.encoder._encode_with_mamba(X)
		S.append(seg_columns(h)); E.append(h[:, 1:].mean(dim=1).float()); I.append(idx)
	return torch.cat(S), torch.cat(E), torch.cat(I)


@torch.no_grad()
def heldout_seg_r2(model, stft_mod, tr_loader, va_loader, device, tg_tr, tg_va, c):
	""" ridge (fixed c) WavLM-segment predictability: fit on tr_loader's clips, R² on va_loader's (uniform, var-weighted). """
	model.eval()
	rng = (torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
	out = {}
	try:
		(Xt, _, It), (Xv, _, Iv) = encode_feats(model, stft_mod, tr_loader, device), encode_feats(model, stft_mod, va_loader, device)
		sd = model.seg_sd
		Yt, Yv = tg_tr.get(It, device)['seg'] / sd, tg_va.get(Iv, device)['seg'] / sd
		W = ridge_fit(Xt.reshape(-1, Xt.shape[-1]), Yt.reshape(-1, 768), c)
		P = Xv.reshape(-1, Xv.shape[-1]).double() @ W
		u, w = r2_scores(Yv.reshape(-1, 768).double(), P, (sd.double() ** 2))
		out = {'r2_heldout_seg': u, 'r2_heldout_seg_vw': w}
	finally:
		torch.set_rng_state(rng[0])
		if rng[1] is not None:
			torch.cuda.set_rng_state_all(rng[1])
		model.train()
	return out


@torch.no_grad()
def sac_cue_table(stft_mod, ds, device, num_workers):
	""" (len(ds), 5) raw SAC cues of every clip in dataset order, computed exactly as in forward() (deterministic data). """
	ld = torch.utils.data.DataLoader(ds, batch_size=256, shuffle=False, num_workers=num_workers)
	rows = []
	for sig in ld:
		_, reim = stft_reim(stft_mod, sig.to(device))
		f = at_module.spatial_features_from_stft(torch.view_as_complex(reim.contiguous()), sample_rate=FS)
		rows.append(torch.stack([f[k].float() for k in SAC_FEATURES], 1).cpu())
	return torch.cat(rows)


def shuffled_sac_tables(args, stft_mod, splits, device):
	""" --sac-shuffle-seed S: per split, the cue table (cached in exp_dir) permuted by ONE fixed permutation,
		perm = randperm(n, Generator.manual_seed(S)): clip i trains with the cues of clip perm[i]. """
	out = {}
	for name, ds in splits.items():
		path = os.path.join(args.exp_dir, f'sac_cue_table_{name}.npy')
		if os.path.exists(path):
			T = torch.from_numpy(np.load(path))
		else:
			t0 = time.time()
			T = sac_cue_table(stft_mod, ds, device, args.num_workers)
			assert T.shape == (len(ds), len(SAC_FEATURES)) and torch.isfinite(T).all(), T.shape
			np.save(path + '.tmp.npy', T.numpy()); os.replace(path + '.tmp.npy', path)
			print(f'[sac shuffle] {name}: cue table {tuple(T.shape)} computed in {time.time() - t0:.0f}s -> {path}', flush=True)
		perm = torch.randperm(len(ds), generator=torch.Generator().manual_seed(args.sac_shuffle_seed))
		np.save(os.path.join(args.exp_dir, f'sac_shuffle_perm_{name}.npy'), perm.numpy())
		print(f'[sac shuffle] {name}: perm seed {args.sac_shuffle_seed}, fixed points {int((perm == torch.arange(len(ds))).sum())}, '
			  f'perm[:5] {perm[:5].tolist()}', flush=True)
		out[name] = T[perm]
	return out


def sac_feats_of(table, idx, device):
	""" the cue dict forward() expects, for dataset indices idx, from a (shuffled) cue table """
	if table is None:
		return None
	c = table[torch.as_tensor(idx).long()].to(device)
	return {k: c[:, j] for j, k in enumerate(SAC_FEATURES)}


@torch.no_grad()
def evaluate(model, stft_mod, loader, device, seed=1234, targets=None, sac_table=None):
	model.eval()
	rng_state = (torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
				 np.random.get_state(), random.getstate())
	torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)  # same masks every evaluation
	tot, n = {}, 0
	for sig, idx in loader:
		_, reim = stft_reim(stft_mod, sig.to(device))
		out = model(reim, targets.get(idx, device) if targets is not None else None, sac_feats=sac_feats_of(sac_table, idx, device))
		for k, v in out.items():
			tot[k] = tot.get(k, 0.0) + float(v) * sig.shape[0]
		n += sig.shape[0]
	torch.set_rng_state(rng_state[0])
	if torch.cuda.is_available():
		torch.cuda.set_rng_state_all(rng_state[1])
	np.random.set_state(rng_state[2]); random.setstate(rng_state[3])
	model.train()
	return {k: v / n for k, v in tot.items()}


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--tar', required=True)
	ap.add_argument('--exp-dir', required=True)
	ap.add_argument('--num-train', type=int, default=50000)
	ap.add_argument('--num-val', type=int, default=None)
	ap.add_argument('--extra-tar', action='append', default=[],
					help="2x data (12-02): another tar's 'pretrain' split (first --num-train clips) appended to the training set; "
						 "validation stays --tar's 'preval'. Repeatable.")
	ap.add_argument('--train-subset', default=None,
					help='data-scaling curve (Yotam 12-08 23:25): text file of clip ids (wav stems of --tar pretrain/, one per line); '
						 'train on those clips only (stats computed on them with the 1x procedure). Default: all --num-train clips.')
	ap.add_argument('--bs', type=int, default=128)
	ap.add_argument('--lr', type=float, default=4e-4)
	ap.add_argument('--nepoch', type=int, default=30)
	ap.add_argument('--mask-patch', type=int, default=150, help='of 256 patches (mono SSAMBA: 300 of 512)')
	ap.add_argument('--recon-lambda', type=float, default=10.0)
	ap.add_argument('--classif-lambda', type=float, default=1.0)
	ap.add_argument('--sac-lambda', type=float, default=0.0)
	ap.add_argument('--sac-sigma', type=float, default=0.613)
	ap.add_argument('--sac-temp', type=float, default=0.15)
	ap.add_argument('--sac-shuffle-seed', type=int, default=None,
					help='shuffled-cue control (Yotam 12-02 21:25): SAC targets use the cues of another clip, by ONE fixed '
						 'dataset-level permutation per split seeded with this (train and val); cue tables cached in exp_dir')
	ap.add_argument('--lr-patience', type=int, default=2)
	ap.add_argument('--seed', type=int, default=1)
	ap.add_argument('--ckpt-every', type=int, default=200)
	ap.add_argument('--log-every', type=int, default=20)
	ap.add_argument('--max-steps', type=int, default=None, help='stop after this many steps (smoke tests)')
	ap.add_argument('--num-workers', type=int, default=4)
	ap.add_argument('--snapshot-epochs', type=int, nargs='*', default=[2, 5, 10, 20])
	ap.add_argument('--input', choices=['ipd', 'ipd3'], default='ipd', help='ipd = ipd16 (log|L|, ILD, cos / sin IPD); ipd3 = interaural only (no log|L|), 11-30')
	ap.add_argument('--device', default='cuda', help='cpu only for code checks')
	ap.add_argument('--init-encoder', default=None, help='reverse stage 2: start from this encoder_*.pth (weights + input stats)')
	ap.add_argument('--hsic-targets', default=None, help='dir of wavlm_pool.py outputs')
	ap.add_argument('--hsic-layers', default='', help='e.g. 5,13')
	ap.add_argument('--hsic-resid', action='store_true', help='targets = residuals after the SAC cues')
	ap.add_argument('--hsic-lambda', type=float, default=0.0)
	ap.add_argument('--hsic-rule-batches', type=int, default=0, help='measure the weight rule on the init model, then exit')
	ap.add_argument('--seg-targets', default=None, help='rs2seg: dir of wavlm_seg_pool.py outputs (needs --hsic-layers)')
	ap.add_argument('--seg-layer', type=int, default=13)
	ap.add_argument('--seg-lambda', type=float, default=0.0)
	ap.add_argument('--seg-penalty', choices=['cka', 'ridge'], default='cka', help='rs2seg = cka; rs2segW = ridge (split-batch ridge R²)')
	ap.add_argument('--seg-ridge-c', type=float, default=0.1, help='ridge α = c · tr(XᵀX) / d')
	ap.add_argument('--seg-r2-every', type=int, default=0, help='also log the held-out segment R² every N steps (ridge mode; dry runs)')
	ap.add_argument('--grad-share-every', type=int, default=0,
					help='RealMAN λ check (12-09): log each loss term\'s share of the encoder gradient every N steps (diagnostic; default off)')
	ap.add_argument('--clip-grad-norm', type=float, default=0.0,
					help='clip the total grad norm over all trainable parameters to this value; 0 = off (12-12)')
	ap.add_argument('--log-grad-norm', action='store_true', help='write grad_norm.jsonl: total / encoder grad norm before clipping, every step (12-12)')
	ap.add_argument('--loss-guard', type=float, default=0.0,
					help='stop (exit 1, GUARD_FIRED.json) if a batch loss is non-finite or > N x the mean of the last 200 steps; 0 = off (12-11)')
	ap.add_argument('--diag-log', default=None,
					help='divergence diagnostic (12-12): per-step MPC / Mamba internals + loss terms to this jsonl (diag_hooks.py); default off')
	ap.add_argument('--warmup-head-steps', type=int, default=0,
					help='freeze the whole encoder (incl. its MPG / MPC heads) for the first N steps: only new heads (SAC) train')
	args = ap.parse_args()
	hsic_layers = [int(x) for x in args.hsic_layers.split(',') if x]
	os.makedirs(args.exp_dir, exist_ok=True)
	device = args.device
	torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)

	ds_train = TarMicSigDataset(args.tar, 'pretrain', args.num_train)
	if args.train_subset:  # data-scaling curve (12-08): nested stratified subsets of the 1x clips
		assert not args.extra_tar, '--train-subset with --extra-tar is not defined'
		ids = [int(l) for l in open(args.train_subset) if l.strip()]
		pos = {int(os.path.basename(n)[:-4]): i for i, n in enumerate(ds_train.names)}
		assert len(set(ids)) == len(ids) and all(i in pos for i in ids), f'{args.train_subset}: duplicate ids or ids outside the 1x clips'
		ds_train = torch.utils.data.Subset(ds_train, [pos[i] for i in ids])
		print(f'[data] train subset {args.train_subset}: {len(ids)} of {len(pos)} clips', flush=True)
	if args.extra_tar:  # 2x data track (Yotam 12-02): more training clips, appended after --tar's (indices 0..n1-1 = --tar)
		ds_train = torch.utils.data.ConcatDataset([ds_train] + [TarMicSigDataset(t, 'pretrain', args.num_train) for t in args.extra_tar])
	ds_val = TarMicSigDataset(args.tar, 'preval', args.num_val)
	print(f'[data] train {len(ds_train)}, val {len(ds_val)}', flush=True)
	kw = dict(num_workers=args.num_workers, pin_memory=device == 'cuda', persistent_workers=args.num_workers > 0)
	val_loader = torch.utils.data.DataLoader(IndexedDataset(ds_val), batch_size=args.bs, shuffle=False, **kw)
	tg_train = tg_val = None
	if hsic_layers:
		tg_train = HSICTargets(args.hsic_targets, 'pretrain', hsic_layers, args.hsic_resid, len(ds_train), args.seg_targets, args.seg_layer)
		tg_val = HSICTargets(args.hsic_targets, 'preval', hsic_layers, args.hsic_resid, len(ds_val), args.seg_targets, args.seg_layer)
	assert not args.seg_targets or hsic_layers, '--seg-targets needs --hsic-layers'
	assert args.seg_lambda == 0 or args.seg_targets, '--seg-lambda needs --seg-targets'
	steps_per_epoch = len(ds_train) // args.bs

	stft_mod = at_module.STFT(win_len=WIN_LEN, win_shift_ratio=WIN_SHIFT_RATIO, nfft=NFFT).to(device)
	model = SSAMBASpatialPretrain(args.mask_patch, args.recon_lambda, args.classif_lambda, args.sac_lambda,
								  args.sac_sigma, args.sac_temp, input_mode=args.input, hsic_layers=hsic_layers,
								  hsic_lambda=args.hsic_lambda, seg_lambda=args.seg_lambda, seg_penalty=args.seg_penalty,
								  seg_ridge_c=args.seg_ridge_c).to(device)
	r2_tr_loader = None
	if args.seg_penalty == 'ridge':
		assert args.seg_targets, '--seg-penalty ridge needs --seg-targets'
		model.seg_sd = torch.as_tensor(seg_target_std(args.seg_targets, args.seg_layer), device=device)
		r2_idx = sorted(np.random.default_rng(12345).choice(len(ds_train), 1024, replace=False).tolist())
		r2_tr_loader = torch.utils.data.DataLoader(torch.utils.data.Subset(IndexedDataset(ds_train), r2_idx), batch_size=args.bs,
												   shuffle=False, num_workers=args.num_workers)
	opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], args.lr, weight_decay=5e-8, betas=(0.95, 0.999))
	sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=args.lr_patience)

	latest = os.path.join(args.exp_dir, 'latest.pth')
	step, best_val = 0, float('inf')
	loss_win = collections.deque(maxlen=200)  # --loss-guard: last batch losses
	if os.path.isfile(latest):
		st = torch.load(latest, map_location='cpu', weights_only=False)
		model.load_state_dict(st['model']); opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched'])
		model.feature_stats, step, best_val = st['feature_stats'], st['step'], st['best_val']
		loss_win.extend(st.get('loss_win', []))
		torch.set_rng_state(st['rng'][0]); np.random.set_state(st['rng'][1]); random.setstate(st['rng'][2])
		print(f'[resume] step {step} = epoch {step // steps_per_epoch}, batch {step % steps_per_epoch}/{steps_per_epoch}', flush=True)
	else:
		stat_loader = torch.utils.data.DataLoader(ds_train, batch_size=args.bs, shuffle=True,
												  generator=torch.Generator().manual_seed(args.seed), num_workers=args.num_workers)
		if args.init_encoder:
			ck = torch.load(args.init_encoder, map_location='cpu', weights_only=False)
			assert ck['meta']['input'] == args.input, (ck['meta']['input'], args.input)
			sd = {k[len(ssamba_spatial.SPATIAL_PREFIX):]: v for k, v in ck['state_dict'].items() if k.startswith(ssamba_spatial.SPATIAL_PREFIX)}
			model.encoder.load_state_dict(sd, strict=True)
			mean, std = torch.tensor(ck['meta']['in_mean']), torch.tensor(ck['meta']['in_std'])
			print(f'[init] encoder from {args.init_encoder} ({len(sd)} tensors, strict); its input stats', flush=True)
		else:
			mean, std = input_stats(model, stft_mod, stat_loader, device)
		model.in_mean.copy_(mean.view_as(model.in_mean).to(device)); model.in_std.copy_(std.view_as(model.in_std).to(device))
		print(f'[stats] input channel mean {mean.tolist()} std {std.tolist()}', flush=True)
		if args.sac_lambda > 0:
			model.feature_stats = sac_feature_stats(stft_mod, stat_loader, device)
			for k in SAC_FEATURES:
				print(f"[stats] {k} mean {model.feature_stats[k]['mean']:.6f} std {model.feature_stats[k]['std']:.6f}", flush=True)
	with open(os.path.join(args.exp_dir, 'args.json'), 'w') as f:
		json.dump(vars(args), f, indent=1)
	# the normalisation statistics this run uses (12-02 23:20: the 2x dry run checks which are loaded); fresh = computed now
	with open(os.path.join(args.exp_dir, 'norm_stats.json'), 'w') as f:
		json.dump({'source': 'resumed checkpoint' if os.path.exists(latest) else 'computed (50 batches, stat_loader seed)',
				   'input_mean': model.in_mean.flatten().tolist(), 'input_std': model.in_std.flatten().tolist(),
				   'sac_feature_stats': getattr(model, 'feature_stats', {})}, f, indent=1)
	shuf = {}
	if args.sac_shuffle_seed is not None:
		assert args.sac_lambda > 0, '--sac-shuffle-seed needs --sac-lambda > 0'
		shuf = shuffled_sac_tables(args, stft_mod, {'pretrain': ds_train, 'preval': ds_val}, device)
	if args.hsic_rule_batches or (hsic_layers and args.max_steps == 0):
		rule = {'init_encoder': args.init_encoder, 'layers': hsic_layers, 'resid': args.hsic_resid}
		rule.update(full_val_cka(model, stft_mod, val_loader, device, tg_val))
		print(f'[hsic] init full-val CKA: {rule}', flush=True)
		if args.hsic_rule_batches:
			P = [p for p in model.encoder.parameters() if p.requires_grad]
			flat = lambda gs: torch.cat([(g if g is not None else torch.zeros_like(p)).flatten() for g, p in zip(gs, P)])
			rl = torch.utils.data.DataLoader(torch.utils.data.Subset(IndexedDataset(ds_train), range(args.hsic_rule_batches * args.bs)),
											 batch_size=args.bs, shuffle=False, num_workers=args.num_workers)
			model.train(); rs, rss = [], []
			for sig, idx in rl:
				_, reim = stft_reim(stft_mod, sig.to(device))
				out = model(reim, tg_train.get(idx, device))
				gc = flat(torch.autograd.grad(out['cka'], P, retain_graph=True, allow_unused=True))
				if 'seg_pen' in out:
					gs = flat(torch.autograd.grad(out['seg_pen'], P, retain_graph=True, allow_unused=True))
				gm = flat(torch.autograd.grad(model.recon_lambda * out['mpg'], P, allow_unused=True))
				rs.append(float(gc.norm() / gm.norm().clamp_min(1e-12)))
				msg = f'[hsic] r = {rs[-1]:.4g} (cka {float(out["cka"]):.4f})'
				if 'seg_pen' in out:
					rss.append(float(gs.norm() / gm.norm().clamp_min(1e-12)))
					msg += f', r_seg = {rss[-1]:.4g} (seg_pen {float(out["seg_pen"]):.4f}, cka_seg {float(out["cka_seg"]):.4f})'
				print(msg, flush=True)
			rule.update({'r': rs, 'r_median': float(np.median(rs)), 'lambda': 0.5 / float(np.median(rs))})
			if rss:
				rule.update({'r_seg': rss, 'r_seg_median': float(np.median(rss)), 'seg_lambda': 0.5 / float(np.median(rss))})
		with open(os.path.join(args.exp_dir, 'hsic_rule.json'), 'w') as f:
			json.dump(rule, f, indent=1)
		print(f'[hsic] rule: {rule}', flush=True)
		return

	def save_latest():
		save_atomic({'model': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(),
					 'feature_stats': model.feature_stats, 'step': step, 'best_val': best_val, 'loss_win': list(loss_win),
					 'rng': (torch.get_rng_state(), np.random.get_state(), random.getstate())}, latest)

	logf = open(os.path.join(args.exp_dir, 'log.jsonl'), 'a')
	total_steps = steps_per_epoch * args.nepoch
	if args.max_steps:
		total_steps = min(total_steps, args.max_steps)
	model.train()
	enc_trainable = [p for p in model.encoder.parameters() if p.requires_grad]
	all_trainable = [p for p in model.parameters() if p.requires_grad]
	enc_ids = {id(p) for p in enc_trainable}
	gnf = open(os.path.join(args.exp_dir, 'grad_norm.jsonl'), 'a') if (args.log_grad_norm or args.clip_grad_norm) else None
	frozen = None
	diagf = None
	if args.diag_log:
		import diag_hooks
		print(f'[diag] hooks on Mamba layers {diag_hooks.install(model)}; per-step log {args.diag_log}', flush=True)
		diagf = open(args.diag_log, 'a')

	def set_warmup(on):
		nonlocal frozen
		if on != frozen:
			for p in enc_trainable:
				p.requires_grad = not on
			frozen = on
			print(f'[warmup] step {step}: encoder {"FROZEN (head-only warm-up)" if on else "trainable"}', flush=True)
	t0, acc = time.time(), {}
	while step < total_steps:
		epoch, start_b = step // steps_per_epoch, step % steps_per_epoch
		# epoch order fixed by (seed, epoch), so a resume continues the same permutation
		perm = torch.randperm(len(ds_train), generator=torch.Generator().manual_seed(args.seed * 1000 + epoch))
		idx = perm[start_b * args.bs: steps_per_epoch * args.bs].tolist()
		loader = torch.utils.data.DataLoader(torch.utils.data.Subset(IndexedDataset(ds_train), idx), batch_size=args.bs, shuffle=False,
											 drop_last=True, num_workers=args.num_workers, pin_memory=device == 'cuda')
		for sig, bidx in loader:
			set_warmup(step < args.warmup_head_steps)
			_, reim = stft_reim(stft_mod, sig.to(device, non_blocking=True))
			if args.grad_share_every and step % args.grad_share_every == 0:
				gs = {'step': step, **grad_share(model, reim, sac_feats_of(shuf.get('pretrain'), bidx, device))}
				print(json.dumps(gs), flush=True); logf.write(json.dumps(gs) + '\n'); logf.flush()
			if diagf is not None:
				diag_hooks.take(model)  # drop stats from the previous step's checkpoint recompute
			out = model(reim, tg_train.get(bidx, device) if tg_train is not None else None,
						sac_feats=sac_feats_of(shuf.get('pretrain'), bidx, device))
			if diagf is not None:
				dg = diag_hooks.take(model)
				for k in ('mpc_clip_argmax', 'mpc_clip_top3'):
					if k in dg:
						dg[k.replace('argmax', 'id').replace('top3', 'top3_ids')] = [int(bidx[j]) for j in (dg[k] if isinstance(dg[k], list) else [dg[k]])]
				diagf.write(json.dumps({'step': step, **{k: float(v) for k, v in out.items()}, **dg,
										'amp': 'none (fp32; no autocast / GradScaler)', 'batch_first_id': int(bidx[0])}) + '\n'); diagf.flush()
			if args.loss_guard:  # checked before the update, so guard_state.pth holds the weights that produced this loss
				lv = float(out['loss'])
				mean = sum(loss_win) / len(loss_win) if len(loss_win) >= 20 else None
				if not math.isfinite(lv) or (mean is not None and lv > args.loss_guard * mean):
					g = {'step': step, 'loss': str(lv), 'running_mean': mean, 'factor': args.loss_guard, 'terms': {k: str(float(v)) for k, v in out.items()},
						 'batch': bidx.tolist(), 'time': time.strftime('%F %T')}
					json.dump(g, open(os.path.join(args.exp_dir, 'GUARD_FIRED.json'), 'w'), indent=1)
					save_atomic({'model': model.state_dict(), 'opt': opt.state_dict(), 'step': step}, os.path.join(args.exp_dir, 'guard_state.pth'))
					raise RuntimeError(f'[GUARD FIRED] step {step}: loss {lv} vs running mean {mean} (limit {args.loss_guard}x)')
				loss_win.append(lv)
			if not torch.isfinite(out['loss']):
				raise RuntimeError(f'non-finite loss at step {step}: { {k: float(v) for k, v in out.items()} }')
			opt.zero_grad(set_to_none=True)
			out['loss'].backward()
			if gnf is not None:  # total norm over all trainable params (what clipping acts on) + encoder-only, before clipping
				gs = [(p.grad.detach(), id(p) in enc_ids) for p in all_trainable if p.grad is not None]
				nt = torch.stack([torch.linalg.vector_norm(g, 2) for g, _ in gs])
				ne = torch.stack([n for n, (_, e) in zip(nt, gs) if e]) if any(e for _, e in gs) else nt.new_zeros(1)
				gn, gn_enc = float(torch.linalg.vector_norm(nt, 2)), float(torch.linalg.vector_norm(ne, 2))
				clipped = bool(args.clip_grad_norm and gn > args.clip_grad_norm)
				if clipped:
					c = args.clip_grad_norm / (gn + 1e-6)
					for g, _ in gs:
						g.mul_(c)
				gnf.write(json.dumps({'step': step, 'gn': gn, 'gn_enc': gn_enc, 'clipped': clipped}) + '\n')
				acc['gn'] = acc.get('gn', 0.0) + gn; acc['clip_frac'] = acc.get('clip_frac', 0.0) + float(clipped)
			opt.step()
			step += 1
			for k, v in out.items():
				acc[k] = acc.get(k, 0.0) + float(v)
			if step % args.log_every == 0:
				rec = {'step': step, 'epoch': step / steps_per_epoch, 'lr': opt.param_groups[0]['lr'],
					   's_per_step': (time.time() - t0) / args.log_every, **{k: v / args.log_every for k, v in acc.items()}}
				if r2_tr_loader is not None and args.seg_r2_every and step % args.seg_r2_every == 0:
					rec.update(heldout_seg_r2(model, stft_mod, r2_tr_loader, val_loader, device, tg_train, tg_val, args.seg_ridge_c))
				print(json.dumps(rec), flush=True); logf.write(json.dumps(rec) + '\n'); logf.flush()
				if gnf is not None:
					gnf.flush()
				acc, t0 = {}, time.time()
			if step % steps_per_epoch == 0 or step == total_steps:
				val = evaluate(model, stft_mod, val_loader, device, targets=tg_val, sac_table=shuf.get('preval'))
				if tg_val is not None:
					val.update(full_val_cka(model, stft_mod, val_loader, device, tg_val))
				if r2_tr_loader is not None:
					val.update(heldout_seg_r2(model, stft_mod, r2_tr_loader, val_loader, device, tg_train, tg_val, args.seg_ridge_c))
				ep = step // steps_per_epoch
				rec = {'step': step, 'epoch': step / steps_per_epoch, 'val': val}
				print(json.dumps(rec), flush=True); logf.write(json.dumps(rec) + '\n'); logf.flush()
				sched.step(val['loss'])
				ck = model.encoder_checkpoint(args)
				if ep in args.snapshot_epochs:  # ~0.4 GB each: only the epochs used for early reads
					save_atomic(ck, os.path.join(args.exp_dir, f'encoder_epoch{ep}.pth'))
				if val['loss'] < best_val:
					best_val = val['loss']
					save_atomic(ck, os.path.join(args.exp_dir, 'best_encoder.pth'))
				save_latest()
			elif step % args.ckpt_every == 0:
				save_latest()
			if step >= total_steps:
				break
	save_atomic(model.encoder_checkpoint(args), os.path.join(args.exp_dir, 'encoder_final.pth'))
	save_latest()
	print(f'[done] {step} steps, best val loss {best_val:.4f}', flush=True)


if __name__ == '__main__':
	main()
