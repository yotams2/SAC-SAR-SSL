""" DTW-MFCC similarity cue for segment-level SAC (Yotam 2026-12-07 11:15; pre-registered in results/decisions.md,
	results c248295). One implementation for Phase 0 (CPU screen) and Phase 1 (GPU, inside the trainer).

	Fixed choices (pre-registered):
	  - signal: mid channel (L + R) / 2, DC removed (per clip)
	  - frames: kaldi framing, 25 ms window / 10 ms hop, snip_edges (= C2's fbank / MFCC grid: 409 frames per 4.112-s clip)
	  - energy VAD: frame energy (sum of squares of the DC-removed mid over the 400-sample frame) in dB; a frame is
	    'energetic' if >= clip max - 30 dB
	  - MFCC: torchaudio kaldi.mfcc with C2 it1's settings (use_energy False, defaults otherwise) and num_ceps 14,
	    c0 dropped -> c1..c13 (13-d)
	  - per-utterance CMVN over the sequence's own frames (std floored at 1e-5)
	  - frame distance: cosine (1 - <a, b> on L2-normalised CMVN'd frames)
	  - DTW: symmetric2 step pattern, D(i, j) = min(D(i-1, j) + c, D(i, j-1) + c, D(i-1, j-1) + 2c), D(-1, -1) = 0
	    (so D(0, 0) = 2 c(0, 0)); Sakoe-Chiba band |i - j| <= r, r = ceil(0.2 * max(n, m)) widened to >= |n - m|;
	    length-normalised cost = D(n-1, m-1) / (n + m)
	  - perplexity targets: copy of spec_objective_pretrain.perplexity_targets_masked (SNE bisection) """
import math
import torch
import torchaudio

FS = 16000
WIN, HOP = 400, 160
VAD_DB = 30.0
BAND = 0.2


def mid_channel(sig):
	""" (nsample, >= 2) or (2, nsample) float tensor -> (nsample,) DC-removed mid """
	sig = torch.as_tensor(sig).float()
	if sig.dim() == 2 and sig.shape[0] in (1, 2) and sig.shape[1] > 2:
		sig = sig.T
	m = 0.5 * (sig[:, 0] + sig[:, 1]) if sig.dim() == 2 and sig.shape[1] >= 2 else sig.reshape(-1)
	return m - m.mean()


def n_frames(nsample):
	return 1 + (nsample - WIN) // HOP if nsample >= WIN else 0


def frame_energy_db(mid):
	""" (nsample,) -> (T,) frame energy in dB, kaldi framing (snip_edges) """
	T = n_frames(mid.shape[0])
	fr = mid[:(T - 1) * HOP + WIN].unfold(0, WIN, HOP)
	return 10 * torch.log10((fr.double() ** 2).sum(1).clamp_min(1e-20)).float()


def energetic(mid, db=VAD_DB):
	e = frame_energy_db(mid)
	return e >= e.max() - db


def mfcc13(mid):
	""" (nsample,) -> (T, 13): c1..c13 """
	m = torchaudio.compliance.kaldi.mfcc(mid.unsqueeze(0), sample_frequency=FS, use_energy=False, num_ceps=14)
	return m[:, 1:].contiguous()


def cmvn_unit(x):
	""" (T, d) -> per-sequence CMVN, then L2-normalised rows (for cosine distance) """
	x = (x - x.mean(0, keepdim=True)) / x.std(0, unbiased=False, keepdim=True).clamp_min(1e-5)
	return torch.nn.functional.normalize(x, dim=1)


def vad_trim(mid, min_frames=10):
	""" Phase 0 segment: first -> last energetic frame (whole clip if fewer than min_frames). -> (start, end) frames """
	v = energetic(mid)
	idx = torch.nonzero(v).flatten()
	if idx.numel() == 0 or int(idx[-1] - idx[0]) + 1 < min_frames:
		return 0, v.numel()
	return int(idx[0]), int(idx[-1]) + 1


def pad_seqs(seqs, device=None):
	""" list of (T_i, d) -> (P, Tmax, d) zero-padded, lengths (P,) """
	L = torch.tensor([s.shape[0] for s in seqs], dtype=torch.long)
	X = torch.zeros(len(seqs), int(L.max()), seqs[0].shape[1])
	for i, s in enumerate(seqs):
		X[i, :s.shape[0]] = s
	return (X.to(device), L.to(device)) if device is not None else (X, L)


def dtw_pairs(X, lx, Y, ly, band=BAND):
	""" Batched exact DTW (anti-diagonal DP). X (P, N, d), Y (P, M, d): L2-normalised CMVN'd frames (zero rows past the
	lengths); lx, ly (P,) lengths. -> (P,) length-normalised symmetric2 cost. """
	P, N, _ = X.shape
	M = Y.shape[1]
	dev = X.device
	inf = float('inf')
	C = 1.0 - torch.bmm(X, Y.transpose(1, 2))  # (P, N, M) cosine distance
	i = torch.arange(N, device=dev).view(1, N, 1)
	j = torch.arange(M, device=dev).view(1, 1, M)
	r = torch.maximum(torch.ceil(band * torch.maximum(lx, ly).float()).long(), (lx - ly).abs()).view(P, 1, 1)
	valid = (i < lx.view(P, 1, 1)) & (j < ly.view(P, 1, 1)) & ((i - j).abs() <= r)
	C = C.masked_fill(~valid, inf)
	D = torch.full((P, N + 1, M + 1), inf, device=dev, dtype=C.dtype)
	D[:, 0, 0] = 0.0
	for k in range(N + M - 1):
		i0, i1 = max(0, k - M + 1), min(N, k + 1)
		ii = torch.arange(i0, i1, device=dev)
		jj = k - ii
		c = C[:, ii, jj]
		up = D[:, ii, jj + 1]       # D(i-1, j)
		left = D[:, ii + 1, jj]     # D(i, j-1)
		diag = D[:, ii, jj]         # D(i-1, j-1)
		D[:, ii + 1, jj + 1] = torch.minimum(torch.minimum(up + c, left + c), diag + 2 * c)
	out = D[torch.arange(P, device=dev), lx, ly]
	return out / (lx + ly).to(out.dtype)


def dtw_from_cost(C, lx, ly, band=BAND):
	""" DTW DP of dtw_pairs on precomputed frame costs C (P, N, M) (values past the lengths ignored) """
	P, N, M = C.shape
	dev = C.device
	i = torch.arange(N, device=dev).view(1, N, 1)
	j = torch.arange(M, device=dev).view(1, 1, M)
	r = torch.maximum(torch.ceil(band * torch.maximum(lx, ly).float()).long(), (lx - ly).abs()).view(P, 1, 1)
	valid = (i < lx.view(P, 1, 1)) & (j < ly.view(P, 1, 1)) & ((i - j).abs() <= r)
	C = C.masked_fill(~valid, float('inf'))
	D = torch.full((P, N + 1, M + 1), float('inf'), device=dev, dtype=C.dtype)
	D[:, 0, 0] = 0.0
	for k in range(N + M - 1):
		i0, i1 = max(0, k - M + 1), min(N, k + 1)
		ii = torch.arange(i0, i1, device=dev)
		jj = k - ii
		c = C[:, ii, jj]
		D[:, ii + 1, jj + 1] = torch.minimum(torch.minimum(D[:, ii, jj + 1] + c, D[:, ii + 1, jj] + c), D[:, ii, jj] + 2 * c)
	out = D[torch.arange(P, device=dev), lx, ly]
	return out / (lx + ly).to(out.dtype)


def dtw_matrix_block(A, B, na=16, nb=256):
	""" all-pairs DTW between lists of L2-normalised sequences, cosine frame cost computed per (na x nb) block with ONE
	matmul (no per-pair copies: for high-dimensional frames, e.g. 6,144-d GRAM-T tokens). Same DP as dtw_pairs. """
	la = torch.tensor([a.shape[0] for a in A]); lb = torch.tensor([b.shape[0] for b in B])
	oa, ob = torch.argsort(la), torch.argsort(lb)
	out = torch.empty(len(A), len(B))
	for s in range(0, len(A), na):
		ia = oa[s:s + na]
		Xa, lxa = pad_seqs([A[int(t)] for t in ia])
		for u in range(0, len(B), nb):
			ib = ob[u:u + nb]
			Yb, lyb = pad_seqs([B[int(t)] for t in ib])
			p, N, d = Xa.shape; q, M, _ = Yb.shape
			C = 1.0 - (Xa.reshape(p * N, d) @ Yb.reshape(q * M, d).T).view(p, N, q, M).permute(0, 2, 1, 3).reshape(p * q, N, M)
			out[ia.view(-1, 1), ib.view(1, -1)] = dtw_from_cost(C, lxa.repeat_interleave(q), lyb.repeat(p)).view(p, q)
	return out


def dtw_matrix(A, B, chunk=4096, device='cpu', progress=None):
	""" all pairs between lists of sequences A (n_a) and B (n_b) -> (n_a, n_b) costs. Pairs are processed in
	length-sorted blocks to limit padding. """
	la = torch.tensor([a.shape[0] for a in A]); lb = torch.tensor([b.shape[0] for b in B])
	oa, ob = torch.argsort(la), torch.argsort(lb)
	out = torch.empty(len(A), len(B))
	nb = max(1, chunk // max(1, len(B)))  # rows of A per block
	if nb < 8:  # B large: block B too
		nb = 8
	bb = max(1, chunk // nb)
	done = 0
	for s in range(0, len(A), nb):
		ia = oa[s:s + nb]
		Xa, lxa = pad_seqs([A[int(t)] for t in ia], device)
		for u in range(0, len(B), bb):
			ib = ob[u:u + bb]
			Yb, lyb = pad_seqs([B[int(t)] for t in ib], device)
			na, nbb = len(ia), len(ib)
			X = Xa.repeat_interleave(nbb, 0); lx = lxa.repeat_interleave(nbb)
			Y = Yb.repeat(na, 1, 1); ly = lyb.repeat(na)
			d = dtw_pairs(X, lx, Y, ly).view(na, nbb).cpu()
			out[ia.view(-1, 1), ib.view(1, -1)] = d
			done += na * nbb
			if progress is not None:
				progress(done)
	return out


def perplexity_targets_masked(cue_dist, perplexity, allowed, n_iter=50):
	""" verbatim copy of spec_objective_pretrain.perplexity_targets_masked (sac-ssamba sac_model.perplexity_targets with
	an allowed-pair mask). Rows sum to 1 over allowed pairs. """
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


def eff_neighbours(w):
	""" rows of weights (sum 1) -> exp(entropy) per row """
	p = w.clamp_min(0)
	H = -(p * torch.log(p.clamp_min(1e-30))).sum(1)
	return H.exp()


# ---- segment windows on C2's token grid (Phase 0 WSJ0 part + Phase 1)
COL = 16          # fbank frames per token column (160 ms)
WCOLS, WHOP = 4, 2
NCOLS = 26
FB_FRAMES = 409   # real frames of a 4.112-s clip; 416 after padding


def clip_windows(mid, keep_frac=0.5, n_real=None):
	""" 4.112-s clip -> list of (col0, f0, f1, kept) for the 12 windows of 4 columns at hop 2 (see clip_windows_from_db) """
	return clip_windows_from_db(frame_energy_db(mid), keep_frac, n_real=n_real)


def clip_windows_from_db(e, keep_frac=0.5, db=VAD_DB, n_real=None):
	""" frame energies (T,) in dB -> list of (col0, f0, f1, kept) for the 12 windows of 4 columns at hop 2 on C2's grid.
	f0 / f1 = real-frame range of the window; frames past T (or n_real) are padding and count as non-energetic.
	kept = >= keep_frac of the window's 64 frame slots are energetic (>= clip max - db). """
	v = e >= e.max() - db
	T = v.numel() if n_real is None else min(v.numel(), n_real)
	out = []
	for c0 in range(0, NCOLS - WCOLS + 1, WHOP):
		f0, f1 = c0 * COL, min((c0 + WCOLS) * COL, T)
		ne = int(v[f0:f1].sum()) if f1 > f0 else 0
		out.append((c0, f0, max(f0, f1), ne >= keep_frac * WCOLS * COL))
	return out
