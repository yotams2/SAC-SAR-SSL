""" GRAM-T headroom check (Yotam 2026-12-05 17:15) step 1: GRAM-T binaural-frame pooled embeddings of the atlas
	spatial-probe TRAIN subset (feats_spatial_train.npz ids: 4,000 clips, 250 rooms), CPU, eval only.
	Readout = our GRAM-T rows' readout exactly: pretrain_probe.PretrainProbe._gramt_batch (task != 'sc2': whole clip)
	-> sac-ssamba gramt_wrapper.GRAMTEncoder (16 -> 32 kHz, one RMS gain for both ears, 2-ch 128-mel n_fft 1024 hop 320,
	non-overlapping 2-s chunks, per-chunk LayerNorm), LAST layer, 'raw' tokens [T_tokens, 8 x 768], mean over the time
	tokens covering real audio (chunk padding excluded) = code/gramt_spatial.py's spatial readout. D = 6,144.
	Weights from the local HF cache only (HF_HUB_OFFLINE=1; no download). Out: exp/cue_atlas/pemb_gramt_spatial_train.npy """
import os, sys, time
os.environ.setdefault('HF_HUB_OFFLINE', '1')
import numpy as np, soundfile, torch
sys.path.insert(0, os.path.expanduser('~/sac-ssamba/src')); sys.path.insert(0, os.path.expanduser('~/sac-ssamba/src/binaural_dual_stream_sac'))
sys.path.insert(0, os.path.expanduser('~/SAC-SAR-SSL/code'))
import pretrain_probe as pp
from data_paths import remap_wav_path
from gramt_wrapper import make_encoder
D = '/scratch200/yotams2/SAC-SAR-SSL/exp/cue_atlas'
dev = 'cpu'
torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))
probe = pp.PretrainProbe.__new__(pp.PretrainProbe); probe.device = dev
# PEMB_MODEL / PEMB_TAG (PinnaNet test 12-07): default = the original GRAM-T run, output name unchanged
MODEL = os.environ.get('PEMB_MODEL', 'labhamlet/gramt-binaural-frame'); TAG = os.environ.get('PEMB_TAG', 'gramt')
enc = make_encoder(MODEL).to(dev).eval()
print(f'[{TAG}] {MODEL} in_channels {enc.in_channels} grid {enc.grid_f}x{enc.grid_t} layers {enc.num_layers} out_dim {enc.output_dim}', flush=True)
ids = [str(i) for i in np.load(f'{D}/feats_spatial_train.npz', allow_pickle=True)['ids']]
SMOKE = int(os.environ.get('GRAMT_SMOKE_N', '0'))  # >0: first N clips only, saved under a _smoke name
if SMOKE:
	ids = ids[:SMOKE]
out, t0, lens = [], time.time(), set()
with torch.no_grad():
	for b in range(0, len(ids), 32):
		wavs = []
		for pth in ids[b:b + 32]:
			x, sr = soundfile.read(remap_wav_path(pth), dtype='float32'); assert sr == 16000 and x.ndim == 2
			lens.add(x.shape[0]); wavs.append(torch.from_numpy(x[:, :2]).T.contiguous())
		out.append(probe._gramt_batch(enc, wavs, 'spatial').float().cpu().numpy())
		if b % 640 == 0:
			print(f'  {b + len(wavs)}/{len(ids)} ({time.time() - t0:.0f}s)', flush=True)
Z = np.concatenate(out).astype(np.float32)
assert Z.shape == (len(ids), enc.output_dim) and np.isfinite(Z).all(), Z.shape
np.save(f'{D}/pemb_{TAG}_spatial_train' + ('_smoke' if SMOKE else '') + '.npy', Z)
print(f'[saved] pemb_{TAG}_spatial_train {Z.shape} in {time.time() - t0:.0f}s; clip lengths (samples) {sorted(lens)}', flush=True)
