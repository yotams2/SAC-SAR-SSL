""" Speech headroom (Yotam 2026-12-07 09:35) step 1: GRAM-T binaural-frame embeddings of the atlas binaural speech-probe
	draws (feats_speech_{sc2,sid,iemocap}_{ref,query}.npz ids, same row order). CPU, fp32, eval only (as gramt_pemb.py,
	12-05). Readout = our GRAM-T speech-probe rows' readout: pretrain_probe.PretrainProbe._gramt_batch with the probe's
	task key (sc2: DC removed, first 1 s, zero-padded; sid / iemocap: whole clip) -> GRAMTEncoder (16 -> 32 kHz, 2-ch
	128-mel, 2-s chunks), LAST layer, raw tokens [T, 8 x 768], mean over the time tokens covering real audio -> 6,144-d.
	The probe ran this on GPU under fp16 autocast; here fp32 on CPU (tiny numerical difference; base accuracies are
	checked against the registry GRAM-T row in the analysis).
	Weights from the local HF cache only (HF_HUB_OFFLINE=1). Out: exp/cue_atlas/pemb_gramt_speech_<task>_<part>.npy
	env GRAMT_SMOKE_N > 0: first N clips of each set, saved under a _smoke name. """
import os, sys, time
os.environ.setdefault('HF_HUB_OFFLINE', '1')
import numpy as np, soundfile, torch
sys.path.insert(0, os.path.expanduser('~/sac-ssamba/src')); sys.path.insert(0, os.path.expanduser('~/sac-ssamba/src/binaural_dual_stream_sac'))
sys.path.insert(0, os.path.expanduser('~/SAC-SAR-SSL/code'))
import pretrain_probe as pp
from data_paths import remap_wav_path
from gramt_wrapper.gramt_encoder import GRAMTEncoder
D = '/scratch200/yotams2/SAC-SAR-SSL/exp/cue_atlas'
dev = 'cpu'
torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))
probe = pp.PretrainProbe.__new__(pp.PretrainProbe); probe.device = dev
enc = GRAMTEncoder(model_id='labhamlet/gramt-binaural-frame').to(dev).eval()
print(f'[gramt] in_channels {enc.in_channels} grid {enc.grid_f}x{enc.grid_t} layers {enc.num_layers} out_dim {enc.output_dim}', flush=True)
SMOKE = int(os.environ.get('GRAMT_SMOKE_N', '0'))
for task in ('sc2', 'sid', 'iemocap'):
	for part in ('ref', 'query'):
		name = f'speech_{task}_{part}'
		dst = f'{D}/pemb_gramt_{name}' + ('_smoke' if SMOKE else '') + '.npy'
		if os.path.exists(dst):
			print(f'[skip] {dst} exists', flush=True); continue
		ids = [str(i) for i in np.load(f'{D}/feats_{name}.npz', allow_pickle=True)['ids']]
		if SMOKE:
			ids = ids[:SMOKE]
		out, t0, lens = [], time.time(), []
		with torch.no_grad():
			for b in range(0, len(ids), 32):
				wavs = []
				for pth in ids[b:b + 32]:
					x, sr = soundfile.read(remap_wav_path(pth), dtype='float32'); assert sr == 16000 and x.ndim == 2
					lens.append(x.shape[0]); wavs.append(torch.from_numpy(x[:, :2]).T.contiguous())
				out.append(probe._gramt_batch(enc, wavs, task).float().cpu().numpy())
				if b % 640 == 0:
					print(f'  {name} {b + len(wavs)}/{len(ids)} ({time.time() - t0:.0f}s)', flush=True)
		Z = np.concatenate(out).astype(np.float32)
		assert Z.shape == (len(ids), enc.output_dim) and np.isfinite(Z).all(), Z.shape
		np.save(dst, Z)
		L = np.array(lens) / 16000
		print(f'[saved] {os.path.basename(dst)} {Z.shape} in {time.time() - t0:.0f}s; clip s min/median/max {L.min():.2f}/{np.median(L):.2f}/{L.max():.2f}', flush=True)
