"""
	C3 targets (Yotam 2026-12-02, RQ3 "soft HuBERT"): the 39-dim MFCC frames of every clip, EXACTLY the features C2 it1's
	k-means saw (hubert_kmeans_labels.mfcc39: kaldi mfcc 13 + delta + delta-delta on the mid channel, 25 / 10 ms,
	409 frames, no normalisation). Output in --out-dir: mfcc_{pretrain,preval}.npy fp16 (N, 416, 39), frames 409..415 = 0
	(never sampled: the trainer draws real frames only). Also checks that the it1 k-means reproduces the stored it1
	labels on the first 200 clips (same features).
"""
import argparse, os, pickle, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage2_pretrain as s2  # noqa: E402
from hubert_kmeans_labels import mfcc39  # noqa: E402
from ssamba_spatial_pretrain import TarMicSigDataset  # noqa: E402


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--tar', required=True)
	ap.add_argument('--out-dir', required=True)
	ap.add_argument('--it1-dir', default='/scratch200/yotams2/SAC-SAR-SSL/exp/hubert_labels')
	ap.add_argument('--num-train', type=int, default=50000)
	ap.add_argument('--num-workers', type=int, default=6)
	args = ap.parse_args()
	os.makedirs(args.out_dir, exist_ok=True)
	torch.set_num_threads(2)
	km = pickle.load(open(os.path.join(args.it1_dir, 'kmeans.pkl'), 'rb'))
	t0 = time.time()
	for name, n in (('pretrain', args.num_train), ('preval', None)):
		ds = TarMicSigDataset(args.tar, name, n)
		out = np.lib.format.open_memmap(os.path.join(args.out_dir, f'mfcc_{name}.npy.tmp'), mode='w+', dtype=np.float16,
										shape=(len(ds), s2.SPEC_T, 39))
		it1 = np.load(os.path.join(args.it1_dir, f'kmeans_labels_{name}.npy'), mmap_mode='r')
		loader = torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=args.num_workers)
		agree = []
		for i, sig in enumerate(loader):
			f = mfcc39(sig)
			out[i, :s2.FB_FRAMES] = f
			out[i, s2.FB_FRAMES:] = 0
			if i < 200:
				agree.append(float((km.predict(f) == it1[i, :s2.FB_FRAMES]).mean()))
			if i % 5000 == 0:
				print(f'[{name}] {i} / {len(ds)} ({time.time() - t0:.0f} s)', flush=True)
		out.flush(); del out
		os.replace(os.path.join(args.out_dir, f'mfcc_{name}.npy.tmp'), os.path.join(args.out_dir, f'mfcc_{name}.npy'))
		print(f'[{name}] done: {len(ds)} clips; it1 label agreement on 200 clips {np.mean(agree):.4f} (expect 1.0)', flush=True)
		assert np.mean(agree) > 0.999, 'MFCC features differ from the it1 k-means features'
	print(f'[done] {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
	main()
