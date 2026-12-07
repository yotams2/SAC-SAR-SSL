"""
	HuBERT iteration-1 targets for spec_objective_pretrain.py --objective hubert (Yotam 2026-12-01, RQ3 arm C2).
	Recipe = fairseq examples/hubert/simple_kmeans (dump_mfcc_feature.py + learn_kmeans.py + dump_km_label.py):
	  - MFCC: torchaudio.compliance.kaldi.mfcc(use_energy=False) on the mid channel (L + R) / 2 of the raw clip, DC removed
	    (as the fbank input), 25 ms / 10 ms, snip_edges -> 409 frames per 4.112-s clip = exactly the fbank input's frames;
	    + delta + delta-delta (torchaudio compute_deltas) -> 39 dims. No further normalisation (as fairseq).
	  - k-means: sklearn MiniBatchKMeans(n_clusters 100, init k-means++, max_iter 100, batch_size 10000, tol 0,
	    max_no_improvement 100, n_init 20, reassignment_ratio 0), fit on the frames of a random 10 % of the training
	    clips (seeded).
	  - labels: every frame of every clip of the split, int16 (n_clips, 416); frames 409..415 (the zero padding of the
	    416-frame grid) = -1.
	Outputs in --out-dir: kmeans.pkl, kmeans_labels_pretrain.npy, kmeans_labels_preval.npy, info.json (inertia, cluster
	usage, frame counts).
"""
import argparse, json, os, pickle, sys, time
import numpy as np
import torch, torchaudio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage2_pretrain as s2  # noqa: E402
from ssamba_spatial_pretrain import TarMicSigDataset  # noqa: E402


SHORT_OK = False  # --short-ok (segSAC Phase 2B, 12-07): clips shorter than 4.112 s (SC2 2.0 s); only their real frames
# are used for the fit and labelled; frames past them stay -1 (= padded, excluded from the CE)


def mfcc39(sig):
	""" (nsample, 2) raw clip -> (409, 39) float32. """
	mid = 0.5 * (sig[:, 0] + sig[:, 1]).float()
	mid = mid - mid.mean()
	m = torchaudio.compliance.kaldi.mfcc(mid.unsqueeze(0), sample_frequency=s2.FS, use_energy=False).T  # (13, T)
	d = torchaudio.functional.compute_deltas(m)
	dd = torchaudio.functional.compute_deltas(d)
	return torch.cat([m, d, dd], 0).T.contiguous().numpy()


def feats(ds, idx, nw):
	loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx), batch_size=None, shuffle=False, num_workers=nw)
	out = []
	for sig in loader:
		f = mfcc39(sig)
		assert f.shape[0] == s2.FB_FRAMES or (SHORT_OK and f.shape[0] < s2.FB_FRAMES), f.shape
		out.append(f)
	return out


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--tar', required=True)
	ap.add_argument('--out-dir', required=True)
	ap.add_argument('--num-train', type=int, default=50000)
	ap.add_argument('--fit-frac', type=float, default=0.1)
	ap.add_argument('--seed', type=int, default=1)
	ap.add_argument('--num-workers', type=int, default=6)
	ap.add_argument('--extra-tar', action='append', default=[], help="2x (12-03): whole 'pretrain' split of each tar appended after --tar's")
	ap.add_argument('--short-ok', action='store_true', help='allow clips shorter than 4.112 s (real frames labelled, rest -1)')
	args = ap.parse_args()
	global SHORT_OK
	SHORT_OK = args.short_ok
	os.makedirs(args.out_dir, exist_ok=True)
	torch.set_num_threads(2)
	from sklearn.cluster import MiniBatchKMeans
	tr = TarMicSigDataset(args.tar, 'pretrain', args.num_train)
	if args.extra_tar:
		tr = torch.utils.data.ConcatDataset([tr] + [TarMicSigDataset(t, 'pretrain', None) for t in args.extra_tar])
	va = TarMicSigDataset(args.tar, 'preval', None)
	rng = np.random.default_rng(args.seed)
	fit_idx = sorted(rng.choice(len(tr), int(round(args.fit_frac * len(tr))), replace=False).tolist())
	t0 = time.time()
	X = np.concatenate(feats(tr, fit_idx, args.num_workers))
	print(f'[fit] {len(fit_idx)} clips, {X.shape[0]} frames x {X.shape[1]} dims ({time.time() - t0:.0f} s)', flush=True)
	km = MiniBatchKMeans(n_clusters=100, init='k-means++', max_iter=100, batch_size=10000, tol=0.0,
						 max_no_improvement=100, n_init=20, reassignment_ratio=0.0, random_state=args.seed, verbose=0)
	km.fit(X)
	inertia = float(-km.score(X) / X.shape[0])
	print(f'[fit] k-means done ({time.time() - t0:.0f} s), mean squared distance per frame {inertia:.2f}', flush=True)
	with open(os.path.join(args.out_dir, 'kmeans.pkl'), 'wb') as f:
		pickle.dump(km, f)
	info = {'fit_clips': len(fit_idx), 'fit_frames': int(X.shape[0]), 'inertia_per_frame': inertia, 'args': vars(args)}
	del X
	for name, ds in (('pretrain', tr), ('preval', va)):
		lab = np.full((len(ds), s2.SPEC_T), -1, dtype=np.int16)
		loader = torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=args.num_workers)
		for i, sig in enumerate(loader):
			f = mfcc39(sig)
			assert f.shape[0] == s2.FB_FRAMES or (SHORT_OK and f.shape[0] < s2.FB_FRAMES), f.shape
			lab[i, :f.shape[0]] = km.predict(f)
			if i % 5000 == 0:
				print(f'[{name}] {i} / {len(ds)} ({time.time() - t0:.0f} s)', flush=True)
		np.save(os.path.join(args.out_dir, f'kmeans_labels_{name}.npy'), lab)
		cnt = np.bincount(lab[lab >= 0].astype(np.int64), minlength=100)
		p = cnt / cnt.sum()
		info[name] = {'clips': len(ds), 'used_clusters': int((cnt > 0).sum()), 'min_count': int(cnt.min()),
					  'max_share': float(p.max()), 'usage_perplexity': float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum()))}
		print(f'[{name}] done: {info[name]}', flush=True)
	with open(os.path.join(args.out_dir, 'info.json'), 'w') as f:
		json.dump(info, f, indent=1)
	print(f'[done] {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
	main()
