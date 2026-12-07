"""
	RQ3 reframed (Yotam 2026-12-01 evening): does the spectral encoder's OBJECTIVE limit its speech probes?
	Same backbone (24-layer SSAMBA base, d 768, 16 x 16 patches, stride 16), front end (stage2_pretrain.spec_input_raw:
	mid channel, kaldi fbank 25 / 10 ms, 128 mel, 409 frames zero-padded to 416, (x - mean) / (2 std) with this data's
	stats), data (unpaired-4s v1, first 50,000 of 'pretrain', 'preval'), schedule (AdamW 4e-4, betas 0.95 / 0.999, wd 5e-8,
	5 % warm-up + cosine to 0.01 x lr, gradient clip at 3 x the running median of 200 norms, bs 128, 10 ep, seed 1) and
	checkpoint format (spec_encoder_*.pth, meta input 'logmel_mid_kaldi10ms', so every specmono10 / stage-2 eval runs
	unchanged) as specmono10 (stage2_pretrain.py --spec-only). Only the objective changes:

	--objective mae (C1, GRAM / MAE-style):
		mask ratio 0.8 of the 208 patches, uniformly at random per clip (166 masked, 42 visible + CLS). The ENCODER sees
		only the visible tokens: patch embedding + CLS + absolute position embedding of the full grid, then the masked
		tokens are dropped (frequency-major order kept), then the 24 Mamba layers + final norm.
		DECODER (pretraining only): Linear 768 -> 512, the visible tokens put back at their positions, a learned mask
		token elsewhere, a learned decoder position embedding (1 + 208), 8 pre-norm Transformer encoder layers (d 512,
		16 heads, FFN 2048, GELU; MAE's default decoder), LayerNorm, Linear 512 -> 256 (one 16 x 16 patch).
		Target: the masked patches of the normalised log-mel input, each patch normalised by its own mean / std (MAE's
		norm_pix_loss). Loss: MSE over masked patches only.
	--objective hubert (C2, HuBERT iteration 1):
		targets = k-means IDs (k 100) of 39-dim MFCC frames (kaldi mfcc 13 + delta + delta-delta, 25 / 10 ms: the SAME
		frames as the fbank input), precomputed by code/hubert_kmeans_labels.py (labels .npy per split, -1 on the 7
		padded frames). Masking: whole time columns (all 8 frequency rows), 13 of the 26 columns (50 %, as HuBERT's
		~49 % of frames) in spans of 1-3 columns; masked patches -> SSAMBA's learned mask embedding, full sequence through
		the encoder (as HuBERT and SSAMBA's own MPG). Whole columns, because a patch with a visible neighbour row in
		the same column would give its frames' IDs away. Head: per masked patch, Linear 768 -> 16 x 100 = the logits of
		the 16 frames of its column (the same 16 targets for the 8 rows of a column); cross-entropy over the masked
		patches' real frames. Logged: CE and frame accuracy.
		--k (12-02): number of k-means classes (100 = it1; 500 = C2-it2, whose labels are column-level IDs from C2 s1's layer
		12, repeated over the 16 frames of each column by code/hubert_it2_labels.py, so the head and loss are unchanged).
	--objective softhubert (C3, 12-02, "soft HuBERT" = frame-level SAC on MFCC distances):
		masking exactly as hubert (13 / 26 columns, spans 1-3, learned mask embedding, full sequence). Head: per masked
		patch, Linear 768 -> 16 x 256 = one embedding per frame of its column (as hubert's 16 x K logits). Per clip,
		--c3-frames (8) distinct (column, frame) pairs are drawn uniformly from the masked columns' real frames, each with a
		random row (frequency patch) of that column -> N = bs x 8 = 1024 anchors per batch. Target: the 39-dim MFCC of
		the same frame (the SAME raw, unnormalised features k-means saw in it1; mfcc_<split>.npy from code/dump_mfcc.py).
		Loss = SAC / CWCL (sac-ssamba src/sac/sac_model.py sac_loss, one group): s_ij = cos(z_i, z_j) / tau (tau 0.3, SAC
		default); w_ij = exp(-(d_ij / sigma)^2) with d = Euclidean MFCC distance and sigma = median off-diagonal d of the
		batch / sqrt(ln 2) (SAC's dynamic_batch_median rule: w = 0.5 at the median distance); for i != j,
		L = mean_i [ - sum_j (w_ij / sum_k w_ik) (s_ij - log sum_{k != i} exp(s_ik)) ]. Logged: effective neighbours
		exp(H(w_i.)) of the targets, sigma.
		12-02 09:45 (Yotam): --c3-target perplexity: SAC's perplexity-calibrated targets (sac_model.perplexity_targets,
		copied below with an allowed-pair mask) at a fixed perplexity (30) instead of the median-rule Gaussian.
		--c3-feats raw | std (it1's 39 dims standardised with the global train mean / std of a seeded 2,000-clip subsample,
		buffers c3_mu / c3_sd) | nc0cmvn (c0 and its delta / delta-delta dropped -> 36 dims, then per-clip mean / variance
		normalisation per dim over the clip's 409 real frames). --c3-mask-same-clip: same-clip pairs get weight 0 (and are
		excluded from the perplexity calibration). Logged: same_clip_mass = per-anchor share of the target mass on frames of
		the same clip (mean, p90).
	C4 (12-02 09:45, Yotam): --objective hubert + --clip-sac-lambda L (> 0) and --clip-cues-dir (code/dump_egemaps.py):
		loss = C2 it1's CE (unchanged) + L * clip-level SAC on eGeMAPS-18, ported from mono SAC eg18 s1 (sac-ssamba
		src/sac/sac_model.py): a SEPARATE forward pass on the UNMASKED clip (as mono SAC), mean over the 208 final-layer
		patch tokens -> fresh head Linear 768-768, LayerNorm, ReLU, Linear 768 -> G x 128 (one 128-d embedding per cue
		group; G = 5: Prosody 3, Vocal_Tract 6, Timbre 4, Voice_Quality 2, Scene 3 dims) -> factorised CWCL (sac_loss),
		averaged over groups: s_ij = cos / tau (tau 0.12), w_ij = exp(-(d_ij / sigma_g)^2) with d = L2 between the
		normalised cues of the group and sigma_g = 1.0 x the global median distance of group g / sqrt(ln 2)
		(offline_global_median, eg18_stats.json). --clip-sac-rule-batches N: measure r = |grad clip SAC| / |grad CE| on the
		encoder (model.spec) of the init model over N batches, lambda = 0.5 / median r -> clip_sac_rule.json, then exit.
	C4p (12-02 10:20, Yotam): --clip-target perplexity --clip-perplexity 10: per-group SAC perplexity-calibrated targets
		(perplexity_targets_masked, allowed = off-diagonal) instead of the median-rule Gaussian; all else as C4. Logged per
		group: clip_eff_<group> = exp(H(w_i.)) of the targets.
	segSAC (12-07 11:15, Yotam; results decisions c248295): --objective hubert + --seg-cues-dir (code/dump_segcues.py)
		+ --seg-sac-lambda L: loss = C2 it1's CE + L * segment-level SAC. Segments = windows of 4 token columns (0.64 s) at
		hop 2 (12 per clip) on the unmasked pass (a separate forward, as C4); a window is kept if >= 50 % of its 64 frame
		slots are energetic (frame energy >= clip max - 30 dB; padded frames never). S (256) kept windows are drawn
		uniformly across the batch. Segment embedding = mean of the final-layer tokens of its 8 rows x 4 columns -> fresh
		head Linear 768-768, LayerNorm, ReLU, Linear 768 -> 128. Cue = DTW-MFCC (code/dtw_mfcc.py: c1..c13, per-window
		CMVN, cosine frame distance, symmetric2, Sakoe-Chiba 20 %, / (n + m)), exact batched anti-diagonal DTW on the GPU
		over the S (S - 1) / 2 pairs; --seg-dist euc20 = the pre-registered fallback (Euclidean between the CMVN'd MFCC
		sequences linearly resampled to 20 frames). Targets: perplexity-calibrated (--seg-perplexity 10) over all j != i,
		THEN same-clip pairs set to 0 and rows renormalised. Loss = CWCL as C3 (tau 0.3; the softmax denominator runs over
		all j != i, as C3 (bm)). Logged: seg_eff_pre / seg_eff_post (exp H of the targets before / after masking),
		seg_same_mass_pre / _post, seg_kept_frac, seg_S, seg_cue_ms (cue + target time, CUDA-synchronised), seg_logS1 =
		log(S - 1). --seg-sac-rule-batches N: measure r = |grad segSAC| / |grad CE| on model.spec of the init model over N
		batches -> seg_sac_rule.json (median r; lambda for share r* = r* / median r), then exit.
	Short clips (12-07, segSAC Phase 2B, pretraining on SC2 train audio = 2.0-s clips): the front end already zero-pads
		the log-mel to 416 frames before normalising (as mono SSAMBA) and the input stats use real frames only.
		--real-frames R (default: all 409 real): columns with no real frame (c >= ceil(R / 16)) are never masked (the
		--mask-cols masked columns are drawn among the real columns), never scored (CE over real frames only, labels -1
		there), excluded from the clip SAC pooling (mean over the real columns' tokens) and from segSAC windows (frames
		>= R are non-energetic and outside every window's MFCC range). --sched-steps N: cosine schedule over exactly N
		steps (5 % warm-up of N) instead of steps_per_epoch x nepoch (use with --max-steps N).
	Outputs as stage2_pretrain.py: latest.pth, log.jsonl, args.json, grad_norm.txt, spec_encoder_{epochN,best,final}.pth.
"""

import argparse
import collections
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
import stage2_pretrain as s2  # noqa: E402
import ssamba_spatial  # noqa: E402
import dtw_mfcc  # noqa: E402
from ssamba_spatial_pretrain import TarMicSigDataset, save_atomic  # noqa: E402

ROWS, COLS, P = s2.SPEC_ROWS, s2.SPEC_COLS, 16 * 16
NPATCH = ROWS * COLS  # 208
K = 100


class IndexedDataset(torch.utils.data.Dataset):
	def __init__(self, ds):
		self.ds = ds

	def __len__(self):
		return len(self.ds)

	def __getitem__(self, i):
		return self.ds[i], i


def encode_tokens(enc, x):
	""" AMBAModel._encode_with_mamba from an already embedded sequence (CLS first, positions added). """
	x = enc.v.pos_drop(x)
	h, r = enc._forward_mamba_layers(x, None)
	if not enc.v.fused_add_norm:
		r = h if r is None else r + enc.v.drop_path(h)
		return enc.v.norm_f(r.to(dtype=enc.v.norm_f.weight.dtype))
	try:  # exactly AMBAModel._encode_with_mamba, including its fallback when the fused kernel is missing
		from mamba_ssm.ops.triton.layernorm import rms_norm_fn, layer_norm_fn, RMSNorm
		fn = rms_norm_fn if (RMSNorm is not None and isinstance(enc.v.norm_f, RMSNorm)) else layer_norm_fn
		return fn(enc.v.drop_path(h), enc.v.norm_f.weight, enc.v.norm_f.bias, eps=enc.v.norm_f.eps, residual=r,
				  prenorm=False, residual_in_fp32=enc.v.residual_in_fp32)
	except (ImportError, TypeError):
		r = h if r is None else r + h
		return enc.v.norm_f(r)


def embed_full(enc, X):
	""" (B, 1 + 208, D): CLS + patch embeddings + absolute positions, as _encode_with_mamba before the layers. """
	B = X.shape[0]
	x = enc.v.patch_embed(X)
	return torch.cat((enc.v.cls_token.expand(B, -1, -1), x), dim=1) + enc.v.pos_embed


def column_spans(B, n_mask, n_cols, device, gen=None):
	""" (B, n_cols) bool: exactly n_mask columns per row, as spans of 1-3 columns at random places (may touch). """
	out = torch.zeros(B, n_cols, dtype=torch.bool)
	for b in range(B):
		while int(out[b].sum()) < n_mask:
			L = random.choice((1, 2, 3))
			s = random.randrange(n_cols)
			for c in range(s, min(n_cols, s + L)):
				if int(out[b].sum()) < n_mask:
					out[b, c] = True
	return out.to(device)


class SpecObjective(nn.Module):
	def __init__(self, objective, mask_ratio=0.8, mask_cols=13, dec_depth=8, dec_dim=512, dec_heads=16,
				 use_checkpointing=True, k=K, c3_dim=256, c3_frames=8, c3_tau=0.3, c3_target='median', c3_perplexity=30.0,
				 c3_feats='raw', c3_mask_same_clip=False, clip_sac_lambda=0.0, clip_stats=None, clip_tau=0.12, clip_proj=128,
				 clip_target='median', clip_perplexity=10.0, seg_on=False, seg_sac_lambda=0.0, seg_S=256, seg_tau=0.3,
				 seg_perplexity=10.0, seg_proj=128, seg_vad_db=30.0, seg_keep=0.5, seg_dist='dtw', real_frames=None):
		super().__init__()
		self.objective = objective
		self.real_frames = s2.FB_FRAMES if real_frames is None else int(real_frames)
		assert 16 <= self.real_frames <= s2.FB_FRAMES
		self.real_cols = math.ceil(self.real_frames / 16)
		if ssamba_spatial.SAC_SSAMBA_SRC not in sys.path:
			sys.path.append(ssamba_spatial.SAC_SSAMBA_SRC)
		from models.both_models import AMBAModel
		cfg = {} if torch.cuda.is_available() else {'fused_add_norm': False}
		self.spec = AMBAModel(fshape=16, tshape=16, fstride=16, tstride=16, input_fdim=s2.N_MELS, input_tdim=s2.SPEC_T,
							  model_size='base', in_chans=1, pretrain_stage=True, vision_mamba_config=cfg)
		self.spec.use_checkpointing = self.spec.v.use_checkpointing = use_checkpointing
		assert self.spec.num_patches == NPATCH
		self.register_buffer('spec_mean', torch.zeros(1))
		self.register_buffer('spec_std', torch.ones(1))
		D = self.spec.original_embedding_dim
		self.spec_only = True  # read by s2.spec_checkpoint
		if objective == 'mae':
			self.n_mask = int(round(mask_ratio * NPATCH))
			self.dec_in = nn.Linear(D, dec_dim)
			self.mask_token = nn.Parameter(torch.zeros(1, 1, dec_dim))
			self.dec_pos = nn.Parameter(torch.zeros(1, 1 + NPATCH, dec_dim))
			nn.init.normal_(self.mask_token, std=0.02); nn.init.normal_(self.dec_pos, std=0.02)
			layer = nn.TransformerEncoderLayer(dec_dim, dec_heads, 4 * dec_dim, dropout=0.0, activation='gelu',
											   batch_first=True, norm_first=True)
			self.decoder = nn.TransformerEncoder(layer, dec_depth)
			self.dec_norm, self.dec_out = nn.LayerNorm(dec_dim), nn.Linear(dec_dim, P)
		elif objective == 'hubert':
			self.mask_cols, self.k = mask_cols, k
			self.head = nn.Linear(D, 16 * k)
			self.clip_sac_lambda, self.clip_tau = clip_sac_lambda, clip_tau
			self.clip_target, self.clip_perplexity = clip_target, clip_perplexity
			self.clip_on = clip_stats is not None
			if self.clip_on:
				self.clip_groups = [list(v) for v in clip_stats['groups'].values()]
				self.clip_group_names = list(clip_stats['groups'].keys())
				self.register_buffer('clip_sigma', torch.tensor([clip_stats['group_medians'][g] / math.sqrt(math.log(2.0))
																 for g in clip_stats['groups']]))
				self.clip_head = nn.Sequential(nn.Linear(D, D), nn.LayerNorm(D), nn.ReLU(inplace=True),
											   nn.Linear(D, len(self.clip_groups) * clip_proj))
				self.clip_proj = clip_proj
			self.seg_on, self.seg_sac_lambda, self.seg_S, self.seg_tau = seg_on, seg_sac_lambda, seg_S, seg_tau
			self.seg_perplexity, self.seg_vad_db, self.seg_keep, self.seg_dist = seg_perplexity, seg_vad_db, seg_keep, seg_dist
			if seg_on:
				self.seg_head = nn.Sequential(nn.Linear(D, D), nn.LayerNorm(D), nn.ReLU(inplace=True), nn.Linear(D, seg_proj))
		elif objective == 'softhubert':
			self.mask_cols, self.c3_dim, self.c3_frames, self.c3_tau = mask_cols, c3_dim, c3_frames, c3_tau
			self.c3_target, self.c3_perplexity, self.c3_feats, self.c3_mask_same_clip = c3_target, c3_perplexity, c3_feats, c3_mask_same_clip
			self.head = nn.Linear(D, 16 * c3_dim)
			self.register_buffer('c3_mu', torch.zeros(39))
			self.register_buffer('c3_sd', torch.ones(39))
		else:
			raise ValueError(objective)
		self.unfold = nn.Unfold(kernel_size=(16, 16), stride=(16, 16))

	def c3_features(self, mf):
		""" (B, 416, 39) raw it1 MFCC -> the frame features C3's distances use. """
		if self.c3_feats == 'raw':
			return mf
		if self.c3_feats == 'std':
			return (mf - self.c3_mu) / self.c3_sd
		keep = [i for i in range(39) if i not in (0, 13, 26)]  # nc0cmvn: drop c0, delta c0, delta-delta c0
		x = mf[..., keep]
		r = x[:, :s2.FB_FRAMES]
		x = (x - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-5)
		return x

	def spec_input(self, sig):
		raw, _ = s2.spec_input_raw(sig)
		return (raw - self.spec_mean) / (2.0 * self.spec_std)

	def clip_sac(self, full, cues):
		""" factorised CWCL on the unmasked clip's mean-pooled tokens (mono SAC sac_loss, offline_global_median). """
		h = encode_tokens(self.spec, full)[:, 1:].float()
		B = h.shape[0]
		h = h.view(B, ROWS, COLS, -1)[:, :, :self.real_cols].mean((1, 2))  # (B, D): mean over the real columns' tokens
		Z = self.clip_head(h).view(B, len(self.clip_groups), self.clip_proj)
		off = ~torch.eye(B, dtype=torch.bool, device=h.device)
		tot, ent = 0.0, 0.0
		self._clip_eff = {}
		for g, idx in enumerate(self.clip_groups):
			c = cues[:, idx]
			if self.clip_target == 'perplexity':
				wn = perplexity_targets_masked(torch.cdist(c, c), self.clip_perplexity, off)
			else:
				w = torch.exp(-(torch.cdist(c, c) / self.clip_sigma[g]) ** 2) * off
				wn = w / (w.sum(1, keepdim=True) + 1e-8)
			self._clip_eff['clip_eff_' + self.clip_group_names[g]] = torch.exp(-(wn * torch.log(wn + 1e-12)).sum(1)).mean().detach()
			zn = F.normalize(Z[:, g], dim=-1)
			sim = zn @ zn.T / self.clip_tau
			logp = sim - torch.log((torch.exp(sim) * off).sum(1, keepdim=True) + 1e-8)
			tot = tot + (-(wn * logp).sum(1)).mean()
			ent = ent + torch.exp(-(wn * torch.log(wn + 1e-12)).sum(1)).mean()
		G = len(self.clip_groups)
		return tot / G, (ent / G).detach()

	def seg_sac(self, full, mf, edb):
		""" segment-level SAC on the unmasked pass. full (B, 209, D) embedded input; mf (B, 409, 13) MFCC c1..c13;
		edb (B, 409) frame energies (dB). -> loss, stats dict """
		B, dev = full.shape[0], full.device
		T, W, HOPW = self.real_frames, dtw_mfcc.WCOLS * 16, dtw_mfcc.WHOP * 16
		h = encode_tokens(self.spec, full)[:, 1:].float().view(B, ROWS, COLS, -1)
		c0s = list(range(0, COLS - dtw_mfcc.WCOLS + 1, dtw_mfcc.WHOP))  # 12 windows
		emb = torch.stack([h[:, :, c:c + dtw_mfcc.WCOLS].mean((1, 2)) for c in c0s], 1)  # (B, 12, D)
		with torch.no_grad():
			e = edb.float()[:, :T]
			en = (e >= e.max(1, keepdim=True).values - self.seg_vad_db).float()
			en = F.pad(en, (0, COLS * 16 - T)).view(B, COLS, 16).sum(2)  # energetic frames per column (padding 0)
			kept = torch.stack([en[:, c:c + dtw_mfcc.WCOLS].sum(1) for c in c0s], 1) >= self.seg_keep * W  # (B, 12)
			kb, kw = kept.nonzero(as_tuple=True)
			S = min(self.seg_S, kb.numel())
			sel = torch.randperm(kb.numel(), device=dev)[:S]
			kb, kw = kb[sel], kw[sel]
		z = self.seg_head(emb[kb, kw])  # (S, proj)
		with torch.no_grad():
			if dev.type == 'cuda':
				torch.cuda.synchronize()
			t0 = time.time()
			mfp = F.pad(mf.float()[:, :T], (0, 0, 0, COLS * 16 - T))  # (B, 416, 13)
			fidx = (kw * HOPW)[:, None] + torch.arange(W, device=dev)[None]  # (S, 64)
			X = mfp[kb[:, None], fidx]  # (S, 64, 13)
			L = (T - kw * HOPW).clamp(max=W)  # 64, or 57 for the last window
			valid = (torch.arange(W, device=dev)[None] < L[:, None]).float()[..., None]
			mu = (X * valid).sum(1, keepdim=True) / L.view(-1, 1, 1)
			sd = (((X - mu) ** 2 * valid).sum(1, keepdim=True) / L.view(-1, 1, 1)).sqrt().clamp_min(1e-5)
			Xn = (X - mu) / sd * valid
			if self.seg_dist == 'dtw':
				Xu = F.normalize(Xn, dim=-1) * valid
				iu, ju = torch.triu_indices(S, S, 1, device=dev)
				d = dtw_mfcc.dtw_pairs(Xu[iu], L[iu], Xu[ju], L[ju])
				Dm = torch.zeros(S, S, device=dev)
				Dm[iu, ju] = d; Dm[ju, iu] = d
			else:  # euc20: each sequence linearly resampled (over its real frames) to 20 frames
				R = torch.stack([F.interpolate(Xn[s, :int(L[s])].T[None], size=20, mode='linear', align_corners=True)[0].T
								 for s in range(S)]) if bool((L != W).any()) else \
					F.interpolate(Xn.transpose(1, 2), size=20, mode='linear', align_corners=True).transpose(1, 2)
				Dm = torch.cdist(R.reshape(S, -1), R.reshape(S, -1))
			off = ~torch.eye(S, dtype=torch.bool, device=dev)
			same = (kb[:, None] == kb[None]) & off
			wn = perplexity_targets_masked(Dm, self.seg_perplexity, off)
			sm_pre = (wn * same).sum(1)
			eff_pre = torch.exp(-(wn * torch.log(wn + 1e-12)).sum(1))
			wn = wn.masked_fill(same, 0.0)
			wn = wn / wn.sum(1, keepdim=True).clamp_min(1e-12)
			if dev.type == 'cuda':
				torch.cuda.synchronize()
			cue_ms = (time.time() - t0) * 1000
		zn = F.normalize(z, dim=-1)
		sim = zn @ zn.T / self.seg_tau
		logp = sim - torch.logsumexp(sim.masked_fill(~off, float('-inf')), dim=1, keepdim=True)
		loss = -(wn * logp.masked_fill(~off, 0.0)).sum(1).mean()
		st = {'seg_eff_pre': eff_pre.mean(), 'seg_eff_post': torch.exp(-(wn * torch.log(wn + 1e-12)).sum(1)).mean(),
			  'seg_same_mass_pre': sm_pre.mean(), 'seg_same_mass_pre_p90': sm_pre.float().quantile(0.9),
			  'seg_same_mass_post': (wn * same).sum(1).mean(), 'seg_kept_frac': kept.float().mean(),
			  'seg_S': torch.tensor(float(S)), 'seg_logS1': torch.tensor(math.log(max(S - 1, 1))),
			  'seg_cue_ms': torch.tensor(cue_ms), 'seg_dist_med': Dm[off].median()}
		return loss, {k: v.detach() for k, v in st.items()}

	def forward(self, sig, labels=None, cues=None, seg=None):
		X = self.spec_input(sig)  # (B, 1, 128, 416)
		B, dev = X.shape[0], X.device
		out = {}
		full = embed_full(self.spec, X)  # (B, 209, D)
		if self.objective == 'mae':
			noise = torch.rand(B, NPATCH, device=dev)
			order = noise.argsort(dim=1)
			vis = order[:, self.n_mask:].sort(dim=1).values  # (B, 42) visible patch indices, grid order kept
			keep = torch.cat([torch.zeros(B, 1, dtype=torch.long, device=dev), vis + 1], dim=1)
			h = encode_tokens(self.spec, full.gather(1, keep[..., None].expand(-1, -1, full.shape[-1])))  # (B, 43, D)
			d = self.dec_in(h.float())
			seq = self.mask_token.expand(B, 1 + NPATCH, -1).clone()
			seq = seq.scatter(1, keep[..., None].expand(-1, -1, d.shape[-1]), d)
			seq = self.decoder(seq + self.dec_pos)
			pred = self.dec_out(self.dec_norm(seq[:, 1:]))  # (B, 208, 256)
			tgt = self.unfold(X.float()).transpose(1, 2)  # (B, 208, 256), frequency-major as the tokens
			tgt = (tgt - tgt.mean(-1, keepdim=True)) / (tgt.var(-1, keepdim=True) + 1e-6).sqrt()
			m = torch.ones(B, NPATCH, device=dev); m.scatter_(1, vis, 0.0)  # 1 = masked
			e = ((pred.float() - tgt) ** 2).mean(-1)
			out['mae'] = (e * m).sum() / m.sum()
			out['loss'] = out['mae']
		elif self.objective == 'softhubert':
			cm = column_spans(B, self.mask_cols, COLS, dev)  # (B, 26), as hubert
			pm = cm[:, None, :].expand(-1, ROWS, -1).reshape(B, NPATCH)
			x = full.clone()
			x[:, 1:] = torch.where(pm[..., None], self.spec.mask_embed.to(x.dtype) + self.spec.v.pos_embed[:, 1:], x[:, 1:])
			h = encode_tokens(self.spec, x)[:, 1:]  # (B, 208, D), frequency-major
			mfcc = self.c3_features(labels.float())  # (B, 416, F)
			real = torch.arange(s2.SPEC_T, device=dev) < s2.FB_FRAMES  # (416,)
			cand = (cm[:, :, None] & real.view(COLS, 16)[None]).reshape(B, COLS * 16)  # (B, 416) masked real frames
			score = torch.rand(B, COLS * 16, device=dev).masked_fill(~cand, -1.0)
			fr = score.topk(self.c3_frames, dim=1).indices  # (B, n) distinct frame indices 16 c + f
			assert bool(cand.gather(1, fr).all()), 'fewer masked real frames than --c3-frames'
			col, f = fr // 16, fr % 16
			row = torch.randint(0, ROWS, col.shape, device=dev)
			tok = h.gather(1, (row * COLS + col)[..., None].expand(-1, -1, h.shape[-1]))  # (B, n, D)
			emb = self.head(tok.float()).view(B, self.c3_frames, 16, self.c3_dim)
			z = emb.gather(2, f[..., None, None].expand(-1, -1, 1, self.c3_dim))[:, :, 0].reshape(-1, self.c3_dim)
			m = mfcc.float().gather(1, fr[..., None].expand(-1, -1, mfcc.shape[-1])).reshape(-1, mfcc.shape[-1])
			N = z.shape[0]
			off = ~torch.eye(N, dtype=torch.bool, device=dev)
			clip = torch.arange(B, device=dev).repeat_interleave(self.c3_frames)
			same = (clip[:, None] == clip[None, :]) & off
			allowed = off & ~same if self.c3_mask_same_clip else off
			d = torch.cdist(m, m)
			sigma = d[off].median().clamp_min(1e-4) / math.sqrt(math.log(2.0))
			if self.c3_target == 'perplexity':
				wn = perplexity_targets_masked(d, self.c3_perplexity, allowed)
			else:
				w = torch.exp(-(d / sigma) ** 2) * allowed
				wn = w / (w.sum(1, keepdim=True) + 1e-8)
			sm = (wn * same).sum(1)
			out['same_clip_mass'] = sm.mean().detach()
			out['same_clip_mass_p90'] = sm.float().quantile(0.9).detach()
			zn = F.normalize(z, dim=-1)
			sim = zn @ zn.T / self.c3_tau
			logp = sim - torch.logsumexp(sim.masked_fill(~off, float('-inf')), dim=1, keepdim=True)
			out['sac'] = -(wn * logp.masked_fill(~off, 0.0)).sum(1).mean()
			out['eff_nb'] = torch.exp(-(wn * torch.log(wn + 1e-12)).sum(1)).mean().detach()
			out['sigma'] = sigma.detach()
			out['loss'] = out['sac']
		else:
			cm = column_spans(B, self.mask_cols, self.real_cols, dev)  # (B, real cols); = (B, 26) unless --real-frames
			if self.real_cols < COLS:  # padding columns never masked
				cm = torch.cat([cm, torch.zeros(B, COLS - self.real_cols, dtype=torch.bool, device=dev)], 1)
			pm = cm[:, None, :].expand(-1, ROWS, -1).reshape(B, NPATCH)  # frequency-major
			x = full.clone()
			x[:, 1:] = torch.where(pm[..., None], self.spec.mask_embed.to(x.dtype) + self.spec.v.pos_embed[:, 1:], x[:, 1:])
			h = encode_tokens(self.spec, x)[:, 1:]  # (B, 208, D)
			logits = self.head(h.float()).view(B, ROWS, COLS, 16, self.k)
			lab = labels.view(B, 1, COLS, 16).expand(-1, ROWS, -1, -1)  # (B, 8, 26, 16), -1 = padded frame
			sel = cm[:, None, :, None].expand(-1, ROWS, -1, 16) & (lab >= 0)
			lg, lb = logits[sel], lab[sel]
			out['ce'] = F.cross_entropy(lg, lb)
			out['frame_acc'] = (lg.argmax(-1) == lb).float().mean().detach()
			out['loss'] = out['ce']
			if self.clip_on and cues is not None:
				out['clip_sac'], out['clip_eff_nb'] = self.clip_sac(full, cues)
				out.update(self._clip_eff)
				out['loss'] = out['ce'] + self.clip_sac_lambda * out['clip_sac']
			if self.seg_on and seg is not None:
				out['seg_sac'], st = self.seg_sac(full, *seg)
				out.update(st)
				out['loss'] = out['loss'] + self.seg_sac_lambda * out['seg_sac']
		return out


def perplexity_targets_masked(cue_dist, perplexity, allowed, n_iter=50):
	""" sac-ssamba src/sac/sac_model.perplexity_targets (SNE bisection on log beta per anchor, entropy = ln perplexity),
	with an allowed-pair mask (N, N) in place of the off-diagonal mask. Rows sum to 1 over allowed pairs. """
	N = cue_dist.shape[0]
	nallow = allowed.sum(1, keepdim=True).float()
	target = torch.log(torch.clamp(nallow, max=float(perplexity)))
	d2 = cue_dist.float() ** 2
	scale = d2[allowed].median().clamp_min(1e-12)
	d2 = (d2 / scale).masked_fill(~allowed, 0.0)
	lo = torch.full((N, 1), -12.0, device=d2.device)
	hi = torch.full((N, 1), 16.0, device=d2.device)
	for _ in range(n_iter):
		mid = (lo + hi) / 2
		logp = torch.log_softmax((-mid.exp() * d2).masked_fill(~allowed, float('-inf')), dim=1)
		H = -(logp.exp() * logp.masked_fill(~allowed, 0.0)).sum(1, keepdim=True)
		too_flat = H > target
		lo = torch.where(too_flat, mid, lo)
		hi = torch.where(too_flat, hi, mid)
	logits = (-((lo + hi) / 2).exp() * d2).masked_fill(~allowed, float('-inf'))
	return torch.softmax(logits, dim=1).detach()


def load_targets(arr, idx, device):
	""" hubert: int16 (N, 416) frame IDs -> long; softhubert: fp16 (N, 416, 39) MFCC -> float. """
	if arr is None:
		return None
	t = torch.as_tensor(np.ascontiguousarray(arr[idx.numpy()]), device=device)
	return t.float() if t.dim() == 3 else t.long()


def load_seg(segc, idx, device):
	""" segSAC: (mfcc13, edb) arrays -> on-device (B, 409, 13), (B, 409) """
	if segc is None:
		return None
	ii = idx.numpy()
	return (torch.as_tensor(np.ascontiguousarray(segc[0][ii]), device=device),
			torch.as_tensor(np.ascontiguousarray(segc[1][ii]), device=device))


@torch.no_grad()
def evaluate(model, loader, device, labels_val, seed=1234, cues_val=None, seg_val=None):
	model.eval()
	rng = (torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
		   np.random.get_state(), random.getstate())
	torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
	tot, n = {}, 0
	for sig, idx in loader:
		lab = load_targets(labels_val, idx, device)
		cue = torch.as_tensor(cues_val[idx.numpy()], device=device).float() if cues_val is not None else None
		out = model(sig.to(device), lab, cue, load_seg(seg_val, idx, device))
		for k, v in out.items():
			tot[k] = tot.get(k, 0.0) + float(v) * sig.shape[0]
		n += sig.shape[0]
	torch.set_rng_state(rng[0])
	if torch.cuda.is_available():
		torch.cuda.set_rng_state_all(rng[1])
	np.random.set_state(rng[2]); random.setstate(rng[3])
	model.train()
	return {k: v / n for k, v in tot.items()}


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--tar', required=True)
	ap.add_argument('--exp-dir', required=True)
	ap.add_argument('--objective', choices=['mae', 'hubert', 'softhubert'], required=True)
	ap.add_argument('--k', type=int, default=K, help='hubert: number of k-means classes in the labels')
	ap.add_argument('--mfcc-dir', default=None, help='softhubert: dir with mfcc_{pretrain,preval}.npy (N, 416, 39) fp16')
	ap.add_argument('--c3-frames', type=int, default=8, help='softhubert: sampled masked frames per clip')
	ap.add_argument('--c3-dim', type=int, default=256)
	ap.add_argument('--c3-tau', type=float, default=0.3)
	ap.add_argument('--c3-target', choices=['median', 'perplexity'], default='median')
	ap.add_argument('--c3-perplexity', type=float, default=30.0)
	ap.add_argument('--c3-feats', choices=['raw', 'std', 'nc0cmvn'], default='raw')
	ap.add_argument('--c3-mask-same-clip', action='store_true')
	ap.add_argument('--clip-sac-lambda', type=float, default=0.0, help='C4: weight of the clip-level eGeMAPS SAC term')
	ap.add_argument('--clip-cues-dir', default=None, help='C4: dir with eg18_{pretrain,preval}.npy + eg18_stats.json')
	ap.add_argument('--clip-tau', type=float, default=0.12)
	ap.add_argument('--clip-target', choices=['median', 'perplexity'], default='median', help='C4: median-rule sigma; C4p: perplexity')
	ap.add_argument('--clip-perplexity', type=float, default=10.0)
	ap.add_argument('--clip-sac-rule-batches', type=int, default=0, help='C4: measure the lambda rule on the init model, then exit')
	ap.add_argument('--seg-cues-dir', default=None, help='segSAC: dir with mfcc13_/edb_{pretrain,preval}.npy (code/dump_segcues.py)')
	ap.add_argument('--seg-sac-lambda', type=float, default=0.0, help='segSAC: weight of the segment-level SAC term')
	ap.add_argument('--seg-S', type=int, default=256)
	ap.add_argument('--seg-tau', type=float, default=0.3)
	ap.add_argument('--seg-perplexity', type=float, default=10.0)
	ap.add_argument('--seg-proj', type=int, default=128)
	ap.add_argument('--seg-vad-db', type=float, default=30.0)
	ap.add_argument('--seg-keep', type=float, default=0.5)
	ap.add_argument('--seg-dist', choices=['dtw', 'euc20'], default='dtw')
	ap.add_argument('--seg-sac-rule-batches', type=int, default=0, help='segSAC: measure the gradient-share ratio on the init model, then exit')
	ap.add_argument('--real-frames', type=int, default=None, help='short clips (SC2, Phase 2B): real fbank frames per clip')
	ap.add_argument('--sched-steps', type=int, default=None, help='cosine schedule length in steps (default steps/epoch x nepoch)')
	ap.add_argument('--c3-std-clips', type=int, default=2000, help='c3-feats std: train clips for the global mean / std')
	ap.add_argument('--labels-dir', default=None, help='hubert: dir with kmeans_labels_{pretrain,preval}.npy')
	ap.add_argument('--mask-ratio', type=float, default=0.8)
	ap.add_argument('--mask-cols', type=int, default=13)
	ap.add_argument('--dec-depth', type=int, default=8)
	ap.add_argument('--dec-dim', type=int, default=512)
	ap.add_argument('--num-train', type=int, default=50000)
	ap.add_argument('--num-val', type=int, default=None)
	ap.add_argument('--bs', type=int, default=128)
	ap.add_argument('--lr', type=float, default=4e-4)
	ap.add_argument('--nepoch', type=int, default=10)
	ap.add_argument('--warmup-frac', type=float, default=0.05)
	ap.add_argument('--min-lr-ratio', type=float, default=0.01)
	ap.add_argument('--grad-clip-median-mult', type=float, default=3.0)
	ap.add_argument('--grad-clip-window', type=int, default=200)
	ap.add_argument('--seed', type=int, default=1)
	ap.add_argument('--ckpt-every', type=int, default=200)
	ap.add_argument('--log-every', type=int, default=20)
	ap.add_argument('--max-steps', type=int, default=None)
	ap.add_argument('--num-workers', type=int, default=4)
	ap.add_argument('--snapshot-epochs', type=int, nargs='*', default=[2, 5])
	ap.add_argument('--device', default='cuda')
	ap.add_argument('--extra-tar', action='append', default=[],
					help="2x data (Yotam 12-03 12:45): more training clips, each tar's whole 'pretrain' split appended after --tar's "
						 "(indices 0..n1-1 = --tar); labels / clip cues must cover the combined index; val stays --tar's preval")
	args = ap.parse_args()
	os.makedirs(args.exp_dir, exist_ok=True)
	device = args.device
	torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)

	ds_train = TarMicSigDataset(args.tar, 'pretrain', args.num_train)
	if args.extra_tar:
		ds_train = torch.utils.data.ConcatDataset([ds_train] + [TarMicSigDataset(t, 'pretrain', None) for t in args.extra_tar])
	ds_val = TarMicSigDataset(args.tar, 'preval', args.num_val)
	labels_tr = labels_val = None
	if args.objective == 'hubert':
		labels_tr = np.load(os.path.join(args.labels_dir, 'kmeans_labels_pretrain.npy'), mmap_mode='r')
		labels_val = np.load(os.path.join(args.labels_dir, 'kmeans_labels_preval.npy'), mmap_mode='r')
		assert labels_tr.shape[0] >= len(ds_train) and labels_val.shape[0] >= len(ds_val), (labels_tr.shape, labels_val.shape)
		assert labels_tr.shape[1] == s2.SPEC_T, labels_tr.shape
		assert int(labels_tr[:200].max()) < args.k and int(labels_val[:200].max()) < args.k, 'labels exceed --k'
	elif args.objective == 'softhubert':
		labels_tr = np.load(os.path.join(args.mfcc_dir, 'mfcc_pretrain.npy'), mmap_mode='r')
		labels_val = np.load(os.path.join(args.mfcc_dir, 'mfcc_preval.npy'), mmap_mode='r')
		assert labels_tr.shape[0] >= len(ds_train) and labels_val.shape[0] >= len(ds_val), (labels_tr.shape, labels_val.shape)
		assert labels_tr.shape[1:] == (s2.SPEC_T, 39), labels_tr.shape
	cues_tr = cues_val = clip_stats = None
	if args.clip_cues_dir:
		assert args.objective == 'hubert', 'clip SAC (C4) is defined on the hubert objective'
		cues_tr = np.load(os.path.join(args.clip_cues_dir, 'eg18_pretrain.npy'))
		cues_val = np.load(os.path.join(args.clip_cues_dir, 'eg18_preval.npy'))
		clip_stats = json.load(open(os.path.join(args.clip_cues_dir, 'eg18_stats.json')))
		assert cues_tr.shape[0] >= len(ds_train) and cues_val.shape[0] >= len(ds_val) and cues_tr.shape[1] == 18
		print(f'[clip sac] lambda {args.clip_sac_lambda}, tau {args.clip_tau}, group medians {clip_stats["group_medians"]}', flush=True)
	seg_tr = seg_val = None
	if args.seg_cues_dir:
		assert args.objective == 'hubert', 'segSAC is defined on the hubert objective'
		seg_tr = tuple(np.load(os.path.join(args.seg_cues_dir, f'{n}_pretrain.npy'), mmap_mode='r') for n in ('mfcc13', 'edb'))
		seg_val = tuple(np.load(os.path.join(args.seg_cues_dir, f'{n}_preval.npy'), mmap_mode='r') for n in ('mfcc13', 'edb'))
		assert seg_tr[0].shape[0] >= len(ds_train) and seg_val[0].shape[0] >= len(ds_val), (seg_tr[0].shape, seg_val[0].shape)
		assert seg_tr[0].shape[1:] == (s2.FB_FRAMES, 13) and seg_tr[1].shape[1:] == (s2.FB_FRAMES,)
		print(f'[seg sac] lambda {args.seg_sac_lambda}, S {args.seg_S}, tau {args.seg_tau}, perplexity {args.seg_perplexity}, '
			  f'dist {args.seg_dist}, vad {args.seg_vad_db} dB, keep {args.seg_keep}', flush=True)
	print(f'[data] train {len(ds_train)}, val {len(ds_val)}', flush=True)
	kw = dict(num_workers=args.num_workers, pin_memory=device == 'cuda', persistent_workers=args.num_workers > 0)
	val_loader = torch.utils.data.DataLoader(IndexedDataset(ds_val), batch_size=args.bs, shuffle=False, **kw)
	steps_per_epoch = len(ds_train) // args.bs

	model = SpecObjective(args.objective, args.mask_ratio, args.mask_cols, args.dec_depth, args.dec_dim, k=args.k,
						  c3_dim=args.c3_dim, c3_frames=args.c3_frames, c3_tau=args.c3_tau, c3_target=args.c3_target,
						  c3_perplexity=args.c3_perplexity, c3_feats=args.c3_feats, c3_mask_same_clip=args.c3_mask_same_clip,
						  clip_sac_lambda=args.clip_sac_lambda, clip_stats=clip_stats, clip_tau=args.clip_tau,
						  clip_target=args.clip_target, clip_perplexity=args.clip_perplexity,
						  seg_on=seg_tr is not None, seg_sac_lambda=args.seg_sac_lambda, seg_S=args.seg_S, seg_tau=args.seg_tau,
						  seg_perplexity=args.seg_perplexity, seg_proj=args.seg_proj, seg_vad_db=args.seg_vad_db,
						  seg_keep=args.seg_keep, seg_dist=args.seg_dist, real_frames=args.real_frames).to(device)
	if args.objective == 'softhubert' and args.c3_feats == 'std' and not os.path.isfile(os.path.join(args.exp_dir, 'latest.pth')):
		sub = np.sort(np.random.default_rng(args.seed).choice(labels_tr.shape[0], args.c3_std_clips, replace=False))
		Xs = np.asarray(labels_tr[sub][:, :s2.FB_FRAMES], dtype=np.float64).reshape(-1, 39)
		model.c3_mu.copy_(torch.as_tensor(Xs.mean(0))); model.c3_sd.copy_(torch.as_tensor(Xs.std(0) + 1e-5))
		print(f'[c3] global MFCC mean / std from {args.c3_std_clips} train clips ({Xs.shape[0]} frames): '
			  f'sd range {Xs.std(0).min():.3f}-{Xs.std(0).max():.3f}', flush=True)
		del Xs
	n_par = {'spec': sum(p.numel() for p in model.spec.parameters()) / 1e6,
			 'total': sum(p.numel() for p in model.parameters()) / 1e6}
	print(f'[model] objective {args.objective}; spectral grid {ROWS}x{COLS}; '
		  + (f'mask {model.n_mask}/{NPATCH} patches (encoder sees {NPATCH - model.n_mask}), decoder {args.dec_depth} x {args.dec_dim}'
			 if args.objective == 'mae' else f'mask {args.mask_cols}/{COLS} columns, '
			 + (f'k {args.k}' if args.objective == 'hubert' else f'{args.c3_frames} frames / clip, dim {args.c3_dim}, tau {args.c3_tau}, '
				f'target {args.c3_target} (perplexity {args.c3_perplexity}), feats {args.c3_feats}, mask same clip {args.c3_mask_same_clip}'))
		  + f'; params (M) { {k: round(v, 1) for k, v in n_par.items()} }', flush=True)
	params = [p for p in model.parameters() if p.requires_grad]
	opt = torch.optim.AdamW(params, args.lr, weight_decay=5e-8, betas=(0.95, 0.999))
	n_sched = args.sched_steps or steps_per_epoch * args.nepoch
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
		print(f'[resume] step {step} = epoch {step // steps_per_epoch}', flush=True)
	else:
		stat_loader = torch.utils.data.DataLoader(ds_train, batch_size=args.bs, shuffle=True,
												  generator=torch.Generator().manual_seed(args.seed), num_workers=args.num_workers)
		m, s = s2.spec_stats(stat_loader, device)
		model.spec_mean.fill_(m); model.spec_std.fill_(s)
		print(f'[stats] spectral fbank mean {m:.4f} std {s:.4f}', flush=True)
	with open(os.path.join(args.exp_dir, 'args.json'), 'w') as f:
		json.dump(vars(args), f, indent=1)
	if args.seg_sac_rule_batches:
		enc = [p for p in model.spec.parameters() if p.requires_grad]
		rl = torch.utils.data.DataLoader(torch.utils.data.Subset(IndexedDataset(ds_train), range(args.seg_sac_rule_batches * args.bs)),
										 batch_size=args.bs, shuffle=False, num_workers=args.num_workers)
		rs, rows = [], []
		for sig, ii in rl:
			out = model(sig.to(device), load_targets(labels_tr, ii, device), None, load_seg(seg_tr, ii, device))
			gn = []
			for term in ('ce', 'seg_sac'):
				g = torch.autograd.grad(out[term], enc, retain_graph=term == 'ce', allow_unused=True)
				gn.append(float(torch.sqrt(sum((x.float() ** 2).sum() for x in g if x is not None))))
			rs.append(gn[1] / gn[0])
			rows.append({'ce': float(out['ce']), 'seg_sac': float(out['seg_sac']), 'g_ce': gn[0], 'g_seg': gn[1], 'r': rs[-1],
						 **{k: float(v) for k, v in out.items() if k.startswith('seg_') and k != 'seg_sac'}})
			print(json.dumps(rows[-1]), flush=True)
		rule = {'batches': rows, 'r_median': float(np.median(rs)),
				'lambda_for_share': {str(r): r / float(np.median(rs)) for r in (0.25, 1.0, 2.5)}}
		with open(os.path.join(args.exp_dir, 'seg_sac_rule.json'), 'w') as f:
			json.dump(rule, f, indent=1)
		print(f'[seg sac rule] median r {rule["r_median"]:.4g} -> lambda {rule["lambda_for_share"]}', flush=True)
		return
	if args.clip_sac_rule_batches:
		enc = [p for p in model.spec.parameters() if p.requires_grad]
		rl = torch.utils.data.DataLoader(torch.utils.data.Subset(IndexedDataset(ds_train), range(args.clip_sac_rule_batches * args.bs)),
										 batch_size=args.bs, shuffle=False, num_workers=args.num_workers)
		rs, rows = [], []
		for sig, ii in rl:
			out = model(sig.to(device), load_targets(labels_tr, ii, device), torch.as_tensor(cues_tr[ii.numpy()], device=device).float())
			gn = []
			for term in ('ce', 'clip_sac'):
				g = torch.autograd.grad(out[term], enc, retain_graph=term == 'ce', allow_unused=True)
				gn.append(float(torch.sqrt(sum((x.float() ** 2).sum() for x in g if x is not None))))
			rs.append(gn[1] / gn[0]); rows.append({'ce': float(out['ce']), 'clip_sac': float(out['clip_sac']), 'g_ce': gn[0],
												   'g_sac': gn[1], 'r': rs[-1], 'clip_eff_nb': float(out['clip_eff_nb']),
												   **{k: float(v) for k, v in out.items() if k.startswith('clip_eff_')}})
			print(json.dumps(rows[-1]), flush=True)
		rule = {'batches': rows, 'r_median': float(np.median(rs)), 'lambda': 0.5 / float(np.median(rs))}
		with open(os.path.join(args.exp_dir, 'clip_sac_rule.json'), 'w') as f:
			json.dump(rule, f, indent=1)
		print(f'[clip sac rule] median r {rule["r_median"]:.4g} -> lambda {rule["lambda"]:.4g}', flush=True)
		return

	def save_latest():
		save_atomic({'model': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(),
					 'step': step, 'best_val': best_val,
					 'rng': (torch.get_rng_state(), np.random.get_state(), random.getstate()),
					 'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
					 'gn_window': list(gn_window)}, latest)

	def save_encoder(tag):
		ck = s2.spec_checkpoint(model, args)
		ck['meta']['trained_with'] = f'spec_objective_{args.objective}'
		save_atomic(ck, os.path.join(args.exp_dir, f'spec_encoder_{tag}.pth'))

	logf = open(os.path.join(args.exp_dir, 'log.jsonl'), 'a')
	gnf = open(os.path.join(args.exp_dir, 'grad_norm.txt'), 'a')
	model.train()
	t0, acc, gmax, gclip = time.time(), {}, 0.0, 0
	while step < total_steps:
		epoch, start_b = step // steps_per_epoch, step % steps_per_epoch
		perm = torch.randperm(len(ds_train), generator=torch.Generator().manual_seed(args.seed * 1000 + epoch))
		idx = perm[start_b * args.bs: steps_per_epoch * args.bs].tolist()
		loader = torch.utils.data.DataLoader(torch.utils.data.Subset(IndexedDataset(ds_train), idx), batch_size=args.bs,
											 shuffle=False, drop_last=True, num_workers=args.num_workers,
											 pin_memory=device == 'cuda',
											 generator=torch.Generator().manual_seed(args.seed * 7919 + step))
		for sig, ii in loader:
			lab = load_targets(labels_tr, ii, device)
			cue = torch.as_tensor(cues_tr[ii.numpy()], device=device).float() if cues_tr is not None else None
			out = model(sig.to(device, non_blocking=True), lab, cue, load_seg(seg_tr, ii, device))
			if not torch.isfinite(out['loss']):
				raise RuntimeError(f'non-finite loss at step {step}: { {k: float(v) for k, v in out.items()} }')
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
				val = evaluate(model, val_loader, device, labels_val, cues_val=cues_val, seg_val=seg_val)
				rec = {'step': step, 'epoch': step / steps_per_epoch, 'val': val}
				print(json.dumps(rec), flush=True); logf.write(json.dumps(rec) + '\n'); logf.flush()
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
	save_encoder('final')
	save_latest()
	print(f'[done] {step} steps, best val loss {best_val:.4f}', flush=True)


if __name__ == '__main__':
	main()
