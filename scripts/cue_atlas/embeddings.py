""" Cue atlas §3 novelty (Yotam 2026-12-02 23:20): pooled embeddings of the reconstruction-only encoders on the 4,000
	pretrain4k clips (same picks as extract.py: sorted RandomState(0).choice over the sorted 1x 'pretrain' names).
	ipd16_nosac (spatial, exp/ssamba_pretrain/ipd16_nosac/encoder_final.pth) and C2 (spectral, HuBERT it1,
	exp/joint_pretrain/specobj_c2/spec_encoder_final.pth, stage-2 front end), each through sac-ssamba pretrain_probe's
	own loaders and its SC2 readout (frozen, eval, CLS dropped, mean over all real patches = 'asis' mean pooling).
	Out: exp/cue_atlas/emb_{ipd16_nosac,c2}.npy (4000, D) float32 + emb_meta.json. """
import json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.expanduser('~/sac-ssamba/src')); sys.path.insert(0, os.path.expanduser('~/sac-ssamba/src/binaural_dual_stream_sac'))
sys.path.insert(0, os.path.expanduser('~/SAC-SAR-SSL/code'))
import pretrain_probe as pp
import ssamba_spatial_pretrain as P
D = '/scratch200/yotams2/SAC-SAR-SSL/exp/cue_atlas'
E = '/scratch200/yotams2/SAC-SAR-SSL/exp'
TAR = f'{E}/../data/MicSig/simu_pretrain.tar'
MODELS = {'ipd16_nosac': ('ipd16', f'{E}/ssamba_pretrain/ipd16_nosac/encoder_final.pth'),
		  'c2': ('stage2_spec', f'{E}/joint_pretrain/specobj_c2/spec_encoder_final.pth')}
dev = 'cuda'
ids = [int(i) for i in np.load(f'{D}/feats_pretrain4k.npz', allow_pickle=True)['ids']]
ds = P.TarMicSigDataset(TAR, 'pretrain', None)
names = sorted((k for k in P.tar_index(TAR) if k.startswith('pretrain/') and not k.endswith('_dp.wav')), key=lambda q: int(os.path.basename(q)[:-4]))
assert ids == sorted(np.random.RandomState(0).choice(len(names), 4000, replace=False).tolist())
assert len(ds) == len(names), (len(ds), len(names))
probe = pp.PretrainProbe.__new__(pp.PretrainProbe); probe.device = dev
probe._ipd16_stft = P.at_module.STFT(win_len=512, win_shift_ratio=0.5, nfft=512).to(dev)
meta = {'n': len(ids), 'readout': 'pretrain_probe SC2 readout: CLS dropped, mean over all real patches (asis mean)', 'models': {}}
for key, (kind, ck) in MODELS.items():
	t0 = time.time()
	if kind == 'ipd16':
		m = pp.load_ipd16_model(ck, dev); m.eval(); fn = lambda w: probe._ipd16_batch(m, w, 'sc2')
	else:
		m = pp.load_stage2_spec_model(ck, dev); m['enc'].eval(); fn = lambda w: probe._stage2_spec_batch(m, w, 'sc2')
	out = []
	with torch.no_grad():
		for b in range(0, len(ids), 32):
			wavs = [torch.from_numpy(ds[i]).T.contiguous() for i in ids[b:b + 32]]  # [2, N]
			out.append(fn(wavs).float().cpu().numpy())
	Z = np.concatenate(out).astype(np.float32)
	assert Z.shape[0] == len(ids) and np.isfinite(Z).all(), Z.shape
	np.save(f'{D}/emb_{key}.npy', Z)
	meta['models'][key] = {'ckpt': ck, 'kind': kind, 'dim': int(Z.shape[1]), 'sec': round(time.time() - t0)}
	print(f'[saved] emb_{key}: {Z.shape} in {time.time() - t0:.0f}s', flush=True)
json.dump(meta, open(f'{D}/emb_meta.json', 'w'), indent=1)
