""" Incremental-relevance check (Yotam 2026-12-03 08:43): pooled base-encoder embeddings of the probe clips.
	ipd16_nosac on the atlas spatial-probe TRAIN subset (feats_spatial_train.npz ids: 4,000 clips, 250 rooms);
	C2 (specobj_c2, stage-2 front end) on the binaural speech-probe draws (feats_speech_{sc2,sid,iemocap}_{ref,query}.npz ids).
	Same loaders / windows / pooling as embeddings.py (pretrain_probe SC2 readout: CLS dropped, mean over all real
	patches = 'asis' mean, D = 768). Out: exp/cue_atlas/pemb_<model>_<set>.npy, same row order as the feats files.
	Also (Yotam 12-03 08:47: primary base = each probe's own readout): for C2 on the SID / ER draws, the probe's SID / ER
	readout = the 8 frequency-row means concatenated (8 x 768): pemb_c2_rowcat_<set>.npy. SC2's own readout is the mean;
	the spatial probes' readout (SSAMBASpatialDownstream token='all': mean over all real patches of the single
	65,792-sample window) equals the mean computed here, so no extra spatial pooling is needed. """
import os, sys, time
import numpy as np, soundfile, torch
sys.path.insert(0, os.path.expanduser('~/sac-ssamba/src')); sys.path.insert(0, os.path.expanduser('~/sac-ssamba/src/binaural_dual_stream_sac'))
sys.path.insert(0, os.path.expanduser('~/SAC-SAR-SSL/code'))
import pretrain_probe as pp
import ssamba_spatial_pretrain as P
from data_paths import remap_wav_path
D = '/scratch200/yotams2/SAC-SAR-SSL/exp/cue_atlas'
E = '/scratch200/yotams2/SAC-SAR-SSL/exp'
dev = 'cuda'
probe = pp.PretrainProbe.__new__(pp.PretrainProbe); probe.device = dev
probe._ipd16_stft = P.at_module.STFT(win_len=512, win_shift_ratio=0.5, nfft=512).to(dev)
JOBS = [('ipd16_nosac', 'ipd16', f'{E}/ssamba_pretrain/ipd16_nosac/encoder_final.pth', ['spatial_train']),
		('c2', 'stage2_spec', f'{E}/joint_pretrain/specobj_c2/spec_encoder_final.pth',
		 [f'speech_{t}_{p}' for t in ('sc2', 'sid', 'iemocap') for p in ('ref', 'query')])]
for key, kind, ck, sets in JOBS:
	if kind == 'ipd16':
		m = pp.load_ipd16_model(ck, dev); m.eval(); fn = lambda w: probe._ipd16_batch(m, w, 'sc2')
	else:
		m = pp.load_stage2_spec_model(ck, dev); m['enc'].eval(); fn = lambda w: probe._stage2_spec_batch(m, w, 'sc2')
		fn_row = lambda w: probe._stage2_spec_batch(m, w, 'sid')
	for s in sets:
		t0 = time.time()
		ids = [str(i) for i in np.load(f'{D}/feats_{s}.npz', allow_pickle=True)['ids']]
		out, out_row = [], []
		row = kind == 'stage2_spec' and ('_sid_' in s or '_iemocap_' in s)
		with torch.no_grad():
			for b in range(0, len(ids), 32):
				wavs = []
				for pth in ids[b:b + 32]:
					x, sr = soundfile.read(remap_wav_path(pth), dtype='float32'); assert sr == 16000 and x.ndim == 2
					wavs.append(torch.from_numpy(x[:, :2]).T.contiguous())
				out.append(fn(wavs).float().cpu().numpy())
				if row:
					out_row.append(fn_row(wavs).float().cpu().numpy())
		Z = np.concatenate(out).astype(np.float32)
		assert Z.shape[0] == len(ids) and np.isfinite(Z).all(), Z.shape
		np.save(f'{D}/pemb_{key}_{s}.npy', Z)
		if row:
			Zr = np.concatenate(out_row).astype(np.float32)
			assert Zr.shape == (len(ids), 8 * Z.shape[1]) and np.isfinite(Zr).all(), Zr.shape
			print(f'  [check] max |mean of row means - mean readout| = {np.abs(Zr.reshape(len(ids), 8, -1).mean(1) - Z).max():.2e}', flush=True)
			np.save(f'{D}/pemb_{key}_rowcat_{s}.npy', Zr)
		print(f'[saved] pemb_{key}_{s}: {Z.shape}' + (f' + rowcat {Zr.shape}' if row else '') + f' in {time.time() - t0:.0f}s', flush=True)
