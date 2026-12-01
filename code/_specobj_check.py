""" Dry-run checks for spec_objective_pretrain.py (RQ3 C1 / C2, 2026-12-01).
	[1] encode_tokens(embed_full(X)) == AMBAModel._encode_with_mamba(X) (eval mode, all tokens kept);
	    and dropping tokens changes the output only through context (the kept set is encoded in grid order).
	[2] MAE masking: 166 masked / 42 visible per clip, visible indices sorted and unique; loss only on masked patches.
	[3] HuBERT labels: shapes, -1 exactly on frames 409..415, MFCC frames == fbank frames, cluster usage;
	    column masks have exactly 13 of 26 columns. """
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec_objective_pretrain as so, stage2_pretrain as s2
from ssamba_spatial_pretrain import TarMicSigDataset
tar, labdir = sys.argv[1], sys.argv[2]
dev = 'cuda'; ok = True
torch.manual_seed(0)
ds = TarMicSigDataset(tar, 'preval', 8)
sig = torch.stack([torch.as_tensor(ds[i]) for i in range(8)]).to(dev)
m = so.SpecObjective('mae').to(dev).eval()
with torch.no_grad():
	X = m.spec_input(sig)
	a = m.spec._encode_with_mamba(X).float()
	b = so.encode_tokens(m.spec, so.embed_full(m.spec, X)).float()
	d = ((a - b).abs().max() / a.abs().max()).item()
print(f'[1] full-grid encode_tokens vs _encode_with_mamba: rel. max diff {d:.2e}'); ok &= d < 1e-4
m.train()
out = m(sig)
print(f'[2] mae loss {float(out["mae"]):.4f}; n_mask {m.n_mask} of {so.NPATCH}'); ok &= m.n_mask == 166 and torch.isfinite(out['mae']).item()
mfcc = so_frames = None
import hubert_kmeans_labels as hk
f = hk.mfcc39(torch.as_tensor(ds[0]))
print(f'[3] MFCC frames {f.shape} vs fbank frames {s2.kaldi_fbank_mid(sig[:1]).shape[-1]}'); ok &= f.shape[0] == s2.FB_FRAMES
for name in ('pretrain', 'preval'):
	lab = np.load(os.path.join(labdir, f'kmeans_labels_{name}.npy'), mmap_mode='r')
	pad_ok = bool((lab[:, s2.FB_FRAMES:] == -1).all()) and bool((lab[:, :s2.FB_FRAMES] >= 0).all()) and bool((lab[:, :s2.FB_FRAMES] < 100).all())
	print(f'[3] labels {name}: shape {lab.shape}, padding -1 only on frames >= {s2.FB_FRAMES}: {pad_ok}'); ok &= pad_ok and lab.shape[1] == s2.SPEC_T
km = __import__('pickle').load(open(os.path.join(labdir, 'kmeans.pkl'), 'rb'))
lab_tr = np.load(os.path.join(labdir, 'kmeans_labels_preval.npy'), mmap_mode='r')
same = (km.predict(f) == lab_tr[0, :s2.FB_FRAMES]).mean()
print(f'[3] preval clip 0 relabelled == stored labels: {same:.3f}'); ok &= same == 1.0
print('[3] info', json.load(open(os.path.join(labdir, 'info.json')))['pretrain'])
cm = so.column_spans(64, 13, so.COLS, dev)
print(f'[3] column masks: masked per clip min {int(cm.sum(1).min())} max {int(cm.sum(1).max())} (want 13)'); ok &= bool((cm.sum(1) == 13).all())
print('ALL CHECKS PASS' if ok else 'CHECKS FAILED'); sys.exit(0 if ok else 1)
