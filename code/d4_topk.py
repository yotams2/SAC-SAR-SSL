""" Phase 0 D4 (Yotam 11-28, no training): does a low-dimensional view of the existing teachers already give
label-aligned distances?

For each teacher, PCA is fitted on its fit rows (centred, no whitening), the rows are projected on the top-k components
and L2-normalised (as the V1b cue), for k = 4, 8, 16, 32, 108 (and the full dimension). Labels are used for
evaluation only. Metrics are teacher_geometry.py's (same probes, pairs and pattern-direction residual):
  room (A′-pad = rir_encoder/a1_pad60; A′ = a1_design1 for reference): paired v2 set, fit [0, 12000), held out
    [12000, 12500), all 124,750 held-out pairs: ridge probe MAE (TDOA, T60, DRR, C50); Spearman of the full k-dim
    distance with |dlabel| and with the reverb factor; residual share outside the 6-label pattern span.
  speech (dry-speech teacher v1_teacher_amba_s1, pooled z-scored tokens): fit = the 10,616 utterances outside the
    held-out scenes, held out = 1,884; SID ridge accuracy; AUC of the k-dim distance, different vs same speaker; share
    of the held-out pair distance outside the SID pattern span (90% energy) = residual.
Usage: python d4_topk.py --out <dir> [--cache <teacher_geometry cache with speech_pooled_z.npy>]
"""
import argparse
import json
import os
import time

import numpy as np

import teacher_geometry as tg

KS = [4, 8, 16, 32, 108]


def pca_views(Xtr, Xte, ks):
	mu = Xtr.mean(0)
	Vt = np.linalg.svd(Xtr - mu, full_matrices=False)[2]
	for k in ks + [Xtr.shape[1]]:
		P = Vt[:k].T
		yield k, tg.l2((Xtr - mu) @ P), tg.l2((Xte - mu) @ P)


def room(rir_dir, log):
	st = np.load(f'{rir_dir}/emb_stats.npz')
	E = (np.load(f'{rir_dir}/emb_paired_v2.npy').astype(np.float64) - st['mean']) / st['std']
	bst = np.load(f'{tg.CEIL}/oracle_B_stats.npz')
	Bz = np.load(f'{tg.CEIL}/oracle_B_paired_v2.npy').astype(np.float64)
	Bn = Bz * bst['std'] + bst['mean']
	Rz = Bz[:tg.NP_TR, 1:]
	pc1 = np.linalg.svd(Rz - Rz.mean(0), full_matrices=False)[2][0]
	rf = ((Bz[:, 1:] - Rz.mean(0)) @ pc1)[tg.NP_TR:]
	pairs = tg.all_pairs(len(E) - tg.NP_TR)
	out = {}
	for k, Xtr, Xte in pca_views(E[:tg.NP_TR], E[tg.NP_TR:], KS):
		probes, geo = tg.spatial_geometry(Xtr, Xte, Bn[:tg.NP_TR], Bn[tg.NP_TR:], pairs, rf)
		out[k] = {'probe_mae': {l: probes[l]['mae'] for l in tg.LABELS}, 'rho': geo['spearman_full_distance'],
				  'residual': geo['pattern']['residual_mean_share'], 'reverb_span_share': geo['pattern']['span:reverb(T60,DRR,C50)']['mean_share']}
		log(f'{os.path.basename(rir_dir)} k {k}: probes ' + ', '.join(f'{l} {out[k]["probe_mae"][l]:.3f}' for l in tg.LABELS[:4]) +
			' | rho ' + ', '.join(f'{l} {v:.2f}' for l, v in out[k]['rho'].items()) + f' | residual {out[k]["residual"]:.3f}')
	return out


def speech(cache, log):
	S = np.load(f'{cache}/speech_pooled_z.npy').astype(np.float64)
	m = np.load(tg.META, allow_pickle=True)
	spk_of = {int(u): str(s) for u, s in zip(m['utt'], m['spk'])}
	spk = np.unique(np.array([spk_of[u] for u in range(len(S))]), return_inverse=True)[1]
	te = np.zeros(len(S), bool)
	te[np.unique(m['assignment'][tg.NP_TR:])] = True
	ytr, yte = spk[~te], spk[te]
	pairs = tg.random_pairs(len(yte), 100000)
	same = [np.where(yte == c)[0] for c in np.unique(yte)]
	si = np.concatenate([np.repeat(g, len(g)) for g in same]); sj = np.concatenate([np.tile(g, len(g)) for g in same])
	keep = si != sj
	i, j = np.concatenate([pairs[0], si[keep]]), np.concatenate([pairs[1], sj[keep]])
	diff = yte[i] != yte[j]
	out = {}
	for k, Xtr, Xte in pca_views(S[~te], S[te], KS):
		p, W, lam, edge = tg.ridge_cv(Xtr, ytr, Xte, classify=True)
		dd = Xte[i] - Xte[j]
		D = np.sqrt((dd ** 2).sum(1))
		M = np.cov(Xtr.T) @ (W - W.mean(1, keepdims=True))
		Q = tg.energy_basis(M, 0.9)
		part = ((dd @ Q) ** 2).sum(1)
		ok = D > 1e-9
		out[k] = {'SID_acc': float((p == yte).mean()), 'auc_full_distance': tg.auc(D, diff),
				  'spearman_vs_diff_speaker': tg.spearman(D[ok], diff[ok].astype(float)),
				  'residual_vs_SID_energy90': float(1 - (part[ok] / D[ok] ** 2).mean()), 'sid_span_dim': int(Q.shape[1])}
		log(f'speech k {k}: SID {out[k]["SID_acc"]:.3f}, AUC {out[k]["auc_full_distance"]:.3f}, residual {out[k]["residual_vs_SID_energy90"]:.3f} (span {Q.shape[1]})')
	return out


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--out', required=True)
	ap.add_argument('--cache', default=f'{tg.X}/exp/teacher_geometry')
	a = ap.parse_args()
	os.makedirs(a.out, exist_ok=True)
	t0 = time.time()
	log = lambda s: print(f'[d4 {time.time() - t0:5.0f}s] {s}', flush=True)
	res = {'protocol': __doc__, 'ks': KS}
	res['speech'] = speech(a.cache, log)
	for name, d in (('A′-pad', f'{tg.X}/exp/rir_encoder/a1_pad60'), ('A′', tg.RIR)):
		res[name] = room(d, log)
	json.dump(res, open(f'{a.out}/d4_topk.json', 'w'), indent=1)
	log(f'-> {a.out}/d4_topk.json')


if __name__ == '__main__':
	main()
