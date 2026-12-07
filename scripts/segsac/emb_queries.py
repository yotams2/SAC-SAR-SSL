""" SC2 segSAC Phase 0: base-encoder embeddings of the 2,000 SC2 VALIDATION queries (phase0.draw(); never the probe
	query / test set). Same readouts as the atlas / speech-headroom ref embeddings (pemb_<base>_speech_sc2_ref.npy):
	c2    : specobj_c2 s1 spec encoder, pretrain_probe _stage2_spec_batch(.., 'sc2') = mean over real patches (768-d);
	        GPU (Mamba kernels are CUDA-only), eval only, nice 100 (as cue_atlas/embeddings_probe.py)
	gramt : GRAM-T binaural-frame, pretrain_probe _gramt_batch(.., 'sc2') (DC removed, first 1 s), last layer, mean over
	        real time tokens, 6,144-d; CPU fp32 (as speech_headroom/gramt_speech_pemb.py)
	Check: the base readout re-run on the first 64 REF clips must match the stored ref embeddings.
	argv: base. Out: exp/segsac/phase0/qemb_<base>.npy """
import os, sys, time
os.environ.setdefault('HF_HUB_OFFLINE', '1')
import numpy as np, soundfile, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phase0 as P0  # noqa: E402
import pretrain_probe as pp  # noqa: E402
from data_paths import remap_wav_path  # noqa: E402
base = sys.argv[1]
dev = 'cuda' if base == 'c2' else 'cpu'
probe = pp.PretrainProbe.__new__(pp.PretrainProbe); probe.device = dev
if base == 'c2':
	m = pp.load_stage2_spec_model('/scratch200/yotams2/SAC-SAR-SSL/exp/joint_pretrain/specobj_c2/spec_encoder_final.pth', dev)
	m['enc'].eval(); fn = lambda w: probe._stage2_spec_batch(m, w, 'sc2')
else:
	from gramt_wrapper.gramt_encoder import GRAMTEncoder
	enc = GRAMTEncoder(model_id='labhamlet/gramt-binaural-frame').to(dev).eval(); fn = lambda w: probe._gramt_batch(enc, w, 'sc2')
rid, _, qid, _ = P0.draw()


def embed(ids):
	out = []
	with torch.no_grad():
		for b in range(0, len(ids), 32):
			wavs = []
			for pth in ids[b:b + 32]:
				x, sr = soundfile.read(remap_wav_path(pth), dtype='float32'); assert sr == 16000 and x.ndim == 2
				wavs.append(torch.from_numpy(x[:, :2]).T.contiguous())
			out.append(fn(wavs).float().cpu().numpy())
	return np.concatenate(out).astype(np.float32)


t0 = time.time()
chk = embed(rid[:64])
ref = np.load(f'{P0.ATLAS}/pemb_{base}_speech_sc2_ref.npy')[:64] if not P0.SMOKE else np.load(f'{P0.ATLAS}/pemb_{base}_speech_sc2_ref.npy')[::15][:64]
rel = float(np.abs(chk - ref).max() / (np.abs(ref).max() + 1e-12))
print(f'[check] ref re-embed max |diff| / max |ref| = {rel:.2e}', flush=True)
assert rel < 2e-2, rel  # GRAM-T ref embeddings: fp32 CPU; C2: GPU fp32 -> tiny differences only
Z = embed(qid)
assert Z.shape[0] == len(qid) and np.isfinite(Z).all()
np.save(f'{P0.OUT}/qemb_{base}.npy', Z)
print(f'[saved] qemb_{base} {Z.shape} in {time.time() - t0:.0f}s', flush=True)
