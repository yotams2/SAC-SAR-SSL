""" PinnaNet smoke test (Yotam 12-07 16:25): load from the HF cache (offline), check ITD buffers, input channels,
	ITD sign on a synthetic delay, wrapper == official extractor + model('raw'), one real atlas clip. CPU. """
import os, sys
os.environ.setdefault('HF_HUB_OFFLINE', '1')
import numpy as np, soundfile, torch
sys.path.insert(0, os.path.expanduser('~/sac-ssamba/src')); sys.path.insert(0, os.path.expanduser('~/SAC-SAR-SSL/code'))
from gramt_wrapper import PinnaNetEncoder
from transformers import AutoFeatureExtractor, AutoModel
torch.manual_seed(0)
M = 'labhamlet/PinnaNet'
enc = PinnaNetEncoder(M, input_sample_rate=32000, loudness_normalise=False).eval()
print(f'[load] itd_mean {enc.itd_mean * 1e6:.2f} us, itd_std {enc.itd_std * 1e6:.1f} us (card 1.7 / 236.6); grid {enc.grid_f}x{enc.grid_t}, '
	  f'layers {enc.num_layers}, out {enc.output_dim}, params {sum(p.numel() for p in enc.net.parameters()) / 1e6:.1f} M', flush=True)
# ITD sign / scale: right ear = left delayed by 8 samples at 32 kHz (0.25 ms) -> sound reaches LEFT first -> negative ITD
x = torch.randn(64000); d = 8
w = torch.stack([x, torch.cat([torch.zeros(d), x[:-d]])])
f, nf = enc.wavs_to_features([w])
print(f'[input] features {tuple(f.shape)} (B, 3 = logmel L / logmel R / ITD, frames, mel); frames {nf}', flush=True)
itd = f[0, 2]  # [T, 128] seconds
print('[itd] median over frames, mel bands 0/10/20/30/40/60: ' + ' '.join(f'{itd[:, b].median() * 1e3:+.3f}' for b in (0, 10, 20, 30, 40, 60)) + ' ms (expect -0.25 where 1/(2 f_c) > 0.25 ms, i.e. f_c < 2 kHz)', flush=True)
# wrapper == official path (32 kHz input, no level change)
ex = AutoFeatureExtractor.from_pretrained(M, trust_remote_code=True); mod = AutoModel.from_pretrained(M, trust_remote_code=True).eval()
a = torch.randn(1, 2, 32000 * 3)
ref = mod(ex(a, sampling_rate=32000, return_tensors='pt')['input_values'], strategy='raw')
h, nt = enc([a[0]])
print(f'[equiv] official {tuple(ref.shape)} wrapper {tuple(h[0].shape)} n_tokens {nt} max|diff| {(ref - h[0]).abs().max():.2e}', flush=True)
assert ref.shape == h[0].shape and torch.allclose(ref, h[0], atol=1e-4)
# real atlas clip through the probe pooling, 16 kHz, -14 dBFS (as our GRAM-T rows)
from data_paths import remap_wav_path
sys.path.insert(0, os.path.expanduser('~/sac-ssamba/src/binaural_dual_stream_sac'))
import pretrain_probe as pp
ids = [str(i) for i in np.load('/scratch200/yotams2/SAC-SAR-SSL/exp/cue_atlas/feats_spatial_train.npz', allow_pickle=True)['ids'][:3]]
enc16 = PinnaNetEncoder(M).eval()
probe = pp.PretrainProbe.__new__(pp.PretrainProbe); probe.device = 'cpu'
ws = [torch.from_numpy(soundfile.read(remap_wav_path(p), dtype='float32')[0][:, :2]).T.contiguous() for p in ids]
with torch.no_grad():
	z = probe._gramt_batch(enc16, ws, 'spatial')
_, nt = enc16(ws)
print(f'[atlas] {len(ws)} clips {ws[0].shape[-1] / 16000:.3f} s -> emb {tuple(z.shape)} finite {bool(torch.isfinite(z).all())}, real tokens {nt}, norm {z.norm(dim=1).tolist()}', flush=True)
print('SMOKE PASS')
