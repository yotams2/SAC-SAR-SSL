""" rs2segW penalty check (2026-12-02 15:45): in-batch split-half ridge R² (the training penalty, batch 128 = 2 x 64 clips
x 16 segments vs d = 768) as a function of c, on frozen checkpoints, eval mode, 20 training batches. """
import sys, numpy as np, torch
sys.argv, specs = sys.argv[:1], sys.argv[1:]
import common.utils_module as at_module
from ssamba_spatial_pretrain import (TarMicSigDataset, IndexedDataset, encode_feats, seg_target_std, split_ridge_r2, HSICTargets,
									 WIN_LEN, WIN_SHIFT_RATIO, NFFT)
from r2_wavlm_diag import load_model
T = '/scratch200/yotams2/SAC-SAR-SSL/exp/wavlm_targets'
dev = 'cuda'
ds = TarMicSigDataset('/scratch200/yotams2/SAC-SAR-SSL/data/MicSig/simu_pretrain.tar', 'pretrain', 50000)
idx = np.random.default_rng(3).permutation(50000)[:20 * 128].tolist()
ld = torch.utils.data.DataLoader(torch.utils.data.Subset(IndexedDataset(ds), idx), batch_size=128, shuffle=False, num_workers=5)
tg = HSICTargets(T, 'pretrain', [], False, 50000, T, 13)
sd = torch.as_tensor(seg_target_std(T, 13), device=dev)
stft = at_module.STFT(win_len=WIN_LEN, win_shift_ratio=WIN_SHIFT_RATIO, nfft=NFFT).to(dev)
for spec in specs:
	label, path = spec.split('=', 1)
	m = load_model(path, dev)
	S, _, I = encode_feats(m, stft, ld, dev)
	Y = tg.get(I, dev)['seg'] / sd
	row = []
	for c in (0.1, 0.3, 1, 3, 10, 30, 100):
		r = [float(split_ridge_r2(S[b * 128:(b + 1) * 128], Y[b * 128:(b + 1) * 128], c)) for b in range(20)]
		row.append(f'c {c}: {np.mean(r):+.4f} ± {np.std(r):.4f}')
	print(f'[{label}] in-batch split R²: ' + ' | '.join(row), flush=True)
	del m; torch.cuda.empty_cache()
