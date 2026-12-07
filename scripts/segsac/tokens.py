""" segSAC Phase 0 headroom controls (Yotam 12-07 12:55; decisions a351176): the encoder's own TOKEN sequences for the
	Phase-0 refs (atlas SC2 REF draw, train) and the 2,000 VALIDATION queries -- exactly the tokens the pooled SC2
	readout averages:
	  c2    : final-layer tokens of the real columns (ceil(n_frames / 16) = 13 for 2-s clips), mean over the 8 frequency
	          rows per column -> (13, 768); GPU (Mamba), fp32 (pretrain_probe._stage2_spec_batch path)
	  gramt : last-layer time tokens covering real audio of the 1-s SC2 crop (pretrain_probe._gramt_batch path), (T, 6,144);
	          CPU fp32
	Check: mean over each sequence == the stored pooled embedding (pemb ref / qemb query). Out: exp/segsac/phase0/
	tok_<base>_<part>.npz (X fp16 = concatenated frames, off = offsets). argv: base """
import math, os, sys, time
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
	js = pp.load_stage2_spec_model('/scratch200/yotams2/SAC-SAR-SSL/exp/joint_pretrain/specobj_c2/spec_encoder_final.pth', dev)
	js['enc'].eval(); s2 = js['s2']

	def seqs(wavs):
		out = []
		for w in wavs:
			w = w.to(dev).float(); assert w.shape[-1] <= pp.IPD16_WIN
			raw, n_real = s2.spec_input_raw(w.T.unsqueeze(0))
			X = (raw - js['mean']) / (2.0 * js['std'])
			h = js['enc']._encode_with_mamba(X)[:, 1:].float()
			ntr = min(s2.SPEC_COLS, math.ceil(n_real / 16))
			out.append(h.reshape(s2.SPEC_ROWS, s2.SPEC_COLS, -1)[:, :ntr].mean(0).cpu())  # (ntr, D)
		return out
else:
	from gramt_wrapper.gramt_encoder import GRAMTEncoder
	torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))
	enc = GRAMTEncoder(model_id='labhamlet/gramt-binaural-frame').to(dev).eval()
	F = torch.nn.functional

	def seqs(wavs):
		ws = []
		for w in wavs:
			w = w.float(); w = w - w.mean(dim=-1, keepdim=True)
			ws.append(F.pad(w, (0, max(0, 16000 - w.shape[-1])))[:, :16000])
		hidden, n_tokens = enc(ws)
		h = hidden[-1].float()
		return [h[i, :n].cpu() for i, n in enumerate(n_tokens)]

rid, _, qid, _ = P0.draw()
for part, ids, ref in (('ref', rid, np.load(f'{P0.ATLAS}/pemb_{base}_speech_sc2_ref.npy')), ('query', qid, np.load(f'{P0.OUT}/qemb_{base}.npy'))):
	t0, S = time.time(), []
	with torch.no_grad():
		for b in range(0, len(ids), 32):
			wavs = []
			for pth in ids[b:b + 32]:
				x, sr = soundfile.read(remap_wav_path(pth), dtype='float32'); assert sr == 16000 and x.ndim == 2
				wavs.append(torch.from_numpy(x[:, :2]).T.contiguous())
			S += seqs(wavs)
	M = np.stack([s.mean(0).numpy() for s in S])
	rel = float(np.abs(M - ref).max() / np.abs(ref).max())
	L = np.array([s.shape[0] for s in S])
	print(f'[{base} {part}] {len(S)} seqs, len min/med/max {L.min()}/{np.median(L):.0f}/{L.max()}, dim {S[0].shape[1]}; '
		  f'mean-of-tokens vs pooled readout max rel diff {rel:.2e} ({time.time() - t0:.0f}s)', flush=True)
	assert rel < 2e-2, rel
	np.savez(f'{P0.OUT}/tok_{base}_{part}.npz', X=np.concatenate([s.numpy() for s in S]).astype(np.float16), off=np.concatenate([[0], np.cumsum(L)]))
print('done', flush=True)
