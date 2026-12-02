"""
	rs2seg targets (Yotam 2026-12-02 12:45): WavLM Base+ L13 (hidden_states[12]) pooled over the SAME 256-ms windows as
	the spatial encoder's 16 time columns, per pretraining clip. Rows = dataset indices (as wavlm_pool.py).

	Alignment (both on the same 65,792-sample = 4.112-s clip, 16 kHz):
	  STFT (common.utils_module.STFT, center=False, win 512, hop 256): frame t covers samples [256 t, 256 t + 512),
	    centre 256 t + 256; 256 frames. Encoder column c = frames 16c .. 16c + 15 (16x16 patches, frequency-major tokens):
	    frame centres 4096 c + 256 .. 4096 c + 4096 -> column window [4096 c + 128, 4096 c + 4224) (centres +- hop / 2).
	  WavLM conv front end (receptive field 400, stride 320): frame j covers [320 j, 320 j + 400), centre 320 j + 200;
	    205 frames. Frame j -> column c iff its centre lies in column c's window: c = floor((320 j + 200 - 128) / 4096).
	  The map, the per-column frame counts and the offset are printed and stored in info_seg.json.
	Output in --out-dir: wavlm_seg_{pretrain,preval}_L13.npy (N, 16, 768) fp16, NOT centred (the trainer centres each
	clip by its own mean). Check: the frame-count-weighted mean of the 16 columns must equal the stored clip-pooled
	wavlm_<split>_L13.npy (fp16 tolerance) -> same rows, same layer, all frames assigned.
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wavlm_spatial as ws  # noqa: E402
from ssamba_spatial_pretrain import TarMicSigDataset, NT  # noqa: E402

LAYER, NCOL, COLF, HOP = 13, 16, 16, 256
W_RF, W_HOP = 400, 320


def column_map(n_wavlm):
	lo = np.arange(NCOL) * COLF * HOP + HOP // 2  # window start = first frame centre - hop / 2
	cen = np.arange(n_wavlm) * W_HOP + W_RF // 2
	col = np.floor((cen - HOP // 2) / (COLF * HOP)).astype(int)
	assert col.min() == 0 and col.max() == NCOL - 1, (col.min(), col.max())
	return col, lo, cen


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--tar', required=True)
	ap.add_argument('--out-dir', required=True)
	ap.add_argument('--num-train', type=int, default=50000)
	ap.add_argument('--bs', type=int, default=64)
	ap.add_argument('--num-workers', type=int, default=5)
	ap.add_argument('--max-clips', type=int, default=None, help='smoke only')
	args = ap.parse_args()
	dev = 'cuda'
	model = ws.load_wavlm().to(dev).eval()
	info = {'model': ws.MODEL_ID, 'layer': LAYER, 'args': vars(args)}
	t0 = time.time()
	M = None
	for split, n in (('pretrain', args.num_train), ('preval', None)):
		ds = TarMicSigDataset(args.tar, split, n)
		N = len(ds) if args.max_clips is None else min(len(ds), args.max_clips)
		loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, range(N)), batch_size=args.bs, shuffle=False,
											 num_workers=args.num_workers)
		out = np.lib.format.open_memmap(os.path.join(args.out_dir, f'wavlm_seg_{split}_L{LAYER}.npy.tmp'), mode='w+',
										dtype=np.float16, shape=(N, NCOL, 768))
		ref = np.load(os.path.join(args.out_dir, f'wavlm_{split}_L{LAYER}.npy'), mmap_mode='r')
		i, err = 0, []
		for sig in loader:
			assert sig.shape[1] == (NT + 1) * HOP, sig.shape  # 65,792 samples = the STFT's 256 frames exactly
			with torch.no_grad():
				h = model(input_values=sig.to(dev).float()[..., :2].mean(-1), output_hidden_states=True).hidden_states[LAYER - 1].float()
			if M is None:
				col, lo, cen = column_map(h.shape[1])
				cnt = np.bincount(col, minlength=NCOL)
				M = torch.zeros(NCOL, h.shape[1], device=dev)
				M[torch.as_tensor(col, device=dev), torch.arange(h.shape[1], device=dev)] = 1.0
				M = M / M.sum(1, keepdim=True)
				info['alignment'] = {
					'wavlm_frames': int(h.shape[1]), 'stft_frames': NT, 'samples': int(sig.shape[1]),
					'column_window_start_samples': lo.tolist(), 'frames_per_column': cnt.tolist(),
					'first_frame_per_column': [int(np.argmax(col == c)) for c in range(NCOL)],
					'offset_note': 'column c window = [4096c + 128, 4096c + 4224) samples (8 ms after the naive 256-ms grid); '
								   'WavLM frame j centre = 320j + 200 samples; j -> c = floor((320j + 72) / 4096)'}
				print(f'[align] {json.dumps(info["alignment"])}', flush=True)
				for c in (0, 1, 7, 15):
					js = np.where(col == c)[0]
					print(f'[align] column {c}: STFT frames {16 * c}..{16 * c + 15} (centres {4096 * c + 256}..{4096 * c + 4096}), '
						  f'WavLM frames {js[0]}..{js[-1]} (centres {cen[js[0]]}..{cen[js[-1]]})', flush=True)
			seg = torch.einsum('cf,bfd->bcd', M, h)  # (b, 16, 768)
			b = seg.shape[0]
			out[i:i + b] = seg.cpu().numpy().astype(np.float16)
			w = torch.as_tensor(cnt / cnt.sum(), device=dev, dtype=torch.float32)
			pooled = torch.einsum('c,bcd->bd', w, seg)
			r = torch.as_tensor(np.asarray(ref[i:i + b]), device=dev, dtype=torch.float32)
			err.append(float(((pooled - r).abs().max(1).values / r.abs().max(1).values).max()))
			i += b
			if (i // b) % 100 == 0:
				print(f'[{split}] {i} / {N} ({time.time() - t0:.0f} s), max rel err vs clip-pooled {max(err):.2e}', flush=True)
		assert i == N
		out.flush(); del out
		assert max(err) < 5e-3, f'{split}: weighted column mean != stored clip-pooled L13 (max rel err {max(err):.3g})'
		os.replace(os.path.join(args.out_dir, f'wavlm_seg_{split}_L{LAYER}.npy.tmp'),
				   os.path.join(args.out_dir, f'wavlm_seg_{split}_L{LAYER}.npy'))
		info[split] = {'clips': N, 'max_rel_err_vs_clip_pooled': max(err), 'sec': round(time.time() - t0)}
		print(f'[{split}] done: {info[split]}', flush=True)
	with open(os.path.join(args.out_dir, 'info_seg.json'), 'w') as f:
		json.dump(info, f, indent=1)
	print(f'[done] {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
	main()
