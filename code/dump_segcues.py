""" Segment-level SAC (Yotam 2026-12-07 11:15; results decisions c248295): per-clip frame cues for the trainer's
	--seg-cues-dir. For every clip of the tar's 'pretrain' (first --num-train) and 'preval' splits:
	  mfcc13_<split>.npy  float32 (N, 409, 13): dtw_mfcc.mfcc13 of the DC-removed mid channel (c1..c13, kaldi framing =
	                      C2's fbank / MFCC grid)
	  edb_<split>.npy     float32 (N, 409): frame energy in dB (dtw_mfcc.frame_energy_db); frames of zero padding
	                      (clips shorter than 4.112 s, Phase 2B) come out at -200 dB and are never energetic
	Clips shorter than 65,792 samples are zero-padded at the end (same as the trainer's front end); info.json records
	the per-split kept fraction of 4-column windows under the pre-registered VAD (>= 50 % frames >= max - 30 dB). """
import argparse, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dtw_mfcc as dm  # noqa: E402
from ssamba_spatial_pretrain import TarMicSigDataset  # noqa: E402

NS = 65792


class Cues(torch.utils.data.Dataset):
	def __init__(self, ds):
		self.ds = ds

	def __len__(self):
		return len(self.ds)

	def __getitem__(self, i):
		sig = torch.as_tensor(self.ds[i]).float()
		n = sig.shape[0]
		if n < NS:
			sig = torch.cat([sig, torch.zeros(NS - n, sig.shape[1])])
		sig = sig[:NS]
		m = 0.5 * (sig[:, 0] + sig[:, 1])
		m[:n] = m[:n] - m[:n].mean()  # DC removed over the real samples; padding stays exactly 0
		f = dm.mfcc13(m)
		e = dm.frame_energy_db(m)
		assert f.shape[0] == dm.FB_FRAMES and e.shape[0] == dm.FB_FRAMES, (f.shape, e.shape)
		e = torch.where(e < -150, torch.full_like(e, -200.0), e)
		kept = [w[3] for w in dm.clip_windows_from_db(e)]
		return f.numpy(), e.numpy(), np.array(kept), n


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--tar', required=True)
	ap.add_argument('--out-dir', required=True)
	ap.add_argument('--num-train', type=int, default=50000)
	ap.add_argument('--num-workers', type=int, default=8)
	args = ap.parse_args()
	os.makedirs(args.out_dir, exist_ok=True)
	torch.set_num_threads(1)
	info, t0 = {'args': vars(args)}, time.time()
	for split, n in (('pretrain', args.num_train), ('preval', None)):
		ds = TarMicSigDataset(args.tar, split, n)
		N = len(ds)
		F = np.lib.format.open_memmap(os.path.join(args.out_dir, f'mfcc13_{split}.npy'), 'w+', np.float32, (N, dm.FB_FRAMES, 13))
		E = np.lib.format.open_memmap(os.path.join(args.out_dir, f'edb_{split}.npy'), 'w+', np.float32, (N, dm.FB_FRAMES))
		kept, lens = np.zeros((N, 12), bool), np.zeros(N, np.int64)
		ld = torch.utils.data.DataLoader(Cues(ds), batch_size=None, shuffle=False, num_workers=args.num_workers)
		for i, (f, e, k, L) in enumerate(ld):
			F[i], E[i], kept[i], lens[i] = f, e, k, L
			if i % 5000 == 0:
				print(f'[{split}] {i} / {N} ({time.time() - t0:.0f} s)', flush=True)
		F.flush(); E.flush()
		assert np.isfinite(F).all() and np.isfinite(E).all()
		info[split] = {'clips': N, 'window_kept_fraction': float(kept.mean()), 'clips_with_no_kept_window': int((~kept.any(1)).sum()),
					   'len_samples_min_max': [int(lens.min()), int(lens.max())]}
		print(f'[{split}] done: {info[split]}', flush=True)
	json.dump(info, open(os.path.join(args.out_dir, 'info.json'), 'w'), indent=1)
	print(f'[done] {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
	main()
