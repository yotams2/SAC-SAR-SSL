"""
	C4 cues (Yotam 2026-12-02 09:45): the eGeMAPS-18 clip cues of mono SAC eg18 s1 (sac-ssamba src/sac/acoustic_features.py,
	features 'f0_mean,f0_var,voiced_len,formant_stats,mfcc,hnr,loudness_cov,centroid,flux,flux_cov' = 18 dims in 5 groups),
	per clip, on the reverberant mid channel (L + R) / 2 of the raw clip, DC removed (unprivileged: signal only).
	Normalisation exactly as that run (calculate_acoustic_feature_stats + extract_acoustic_features): mean / std over the
	training clips, c = clamp((x - mean) / (3 std), -1, 1); per-group global median of the pairwise L2 distances on a seeded
	2,000-clip training subsample (offline_global_median). Outputs in --out-dir: eg18_{pretrain,preval}_raw.npy (N, 18)
	fp32, eg18_{pretrain,preval}.npy normalised, eg18_stats.json (features, groups, mean, std, group_medians).
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ssamba_spatial  # noqa: E402,F401  (puts sac-ssamba src on the path via SAC_SSAMBA_SRC)
from ssamba_spatial_pretrain import TarMicSigDataset  # noqa: E402

FEATURES = 'f0_mean,f0_var,voiced_len,formant_stats,mfcc,hnr,loudness_cov,centroid,flux,flux_cov'


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--tar', required=True)
	ap.add_argument('--out-dir', required=True)
	ap.add_argument('--num-train', type=int, default=50000)
	ap.add_argument('--bs', type=int, default=64)
	ap.add_argument('--num-workers', type=int, default=5)
	ap.add_argument('--seed', type=int, default=1)
	ap.add_argument('--extra-tar', action='append', default=[], help="2x (12-03): whole 'pretrain' split of each tar appended after --tar's")
	args = ap.parse_args()
	os.makedirs(args.out_dir, exist_ok=True)
	sys.path.insert(0, os.environ['SAC_SSAMBA_SRC'])
	from sac.acoustic_features import extract_acoustic_features, get_feature_groups
	groups, _ = get_feature_groups(FEATURES)
	dev = 'cuda'
	t0 = time.time()
	raw = {}
	for split, n in (('pretrain', args.num_train), ('preval', None)):
		ds = TarMicSigDataset(args.tar, split, n)
		if split == 'pretrain' and args.extra_tar:
			ds = torch.utils.data.ConcatDataset([ds] + [TarMicSigDataset(t, 'pretrain', None) for t in args.extra_tar])
		loader = torch.utils.data.DataLoader(ds, batch_size=args.bs, shuffle=False, num_workers=args.num_workers)
		out = []
		for i, sig in enumerate(loader):
			mid = 0.5 * (sig[..., 0] + sig[..., 1]).float().to(dev)
			mid = mid - mid.mean(1, keepdim=True)
			out.append(extract_acoustic_features(mid, 16000, feature_stats=None, features_list=FEATURES, normalize=False).cpu().numpy())
			if i % 100 == 0:
				print(f'[{split}] {i * args.bs} / {len(ds)} ({time.time() - t0:.0f} s)', flush=True)
		raw[split] = np.concatenate(out).astype(np.float32)
		assert raw[split].shape == (len(ds), 18), raw[split].shape
		print(f'[{split}] done: {raw[split].shape}, non-finite {int((~np.isfinite(raw[split])).sum())}', flush=True)
		np.save(os.path.join(args.out_dir, f'eg18_{split}_raw.npy'), raw[split])
	tr = raw['pretrain'].astype(np.float64)
	mean, std = tr.mean(0), tr.std(0, ddof=1)
	norm = {k: np.clip((v - mean) / (3.0 * std + 1e-6), -1.0, 1.0).astype(np.float32) for k, v in raw.items()}
	for k, v in norm.items():
		np.save(os.path.join(args.out_dir, f'eg18_{k}.npy'), v)
	sub = norm['pretrain'][np.random.default_rng(args.seed).choice(len(tr), 2000, replace=False)]
	med = {}
	for g, idx in groups.items():
		d = torch.cdist(torch.as_tensor(sub[:, idx]), torch.as_tensor(sub[:, idx]))
		med[g] = max(float(d[~torch.eye(len(sub), dtype=torch.bool)].median()), 1e-4)
	stats = {'features': FEATURES, 'groups': groups, 'mean': mean.tolist(), 'std': std.tolist(), 'group_medians': med,
			 'clip_frac': {k: float((np.abs(v) >= 1.0).mean()) for k, v in norm.items()}}
	with open(os.path.join(args.out_dir, 'eg18_stats.json'), 'w') as f:
		json.dump(stats, f, indent=1)
	print(json.dumps(stats), flush=True)
	print(f'[done] {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
	main()
