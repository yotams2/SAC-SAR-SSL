""" Headroom across bases (Yotam 2026-12-07 ~23:10; pre-registered decisions.md 23:15) step 1: pooled spatial-encoder
	embeddings of the Interspeech SAR-SSL (MC-Conformer) checkpoints on the atlas spatial-probe TRAIN subset
	(feats_spatial_train.npz ids: the same 4,000 clips / 250 rooms as the ipd16_nosac / GRAM-T / PinnaNet checks), CPU, eval only.
	Readout = the Interspeech linear eval exactly (run_downstream.py --upstream sarssl with its defaults ds_embed 'spat',
	ds_token 'all', ds_head 'mlp'): STFTLearner.data_preprocess (512-pt STFT, hop 256, DC bin dropped, divided by the
	mean |STFT| of mic 1) -> SARSSL(pretrain=False) -> spatial encoder final output, mean over all time patches = the
	vector the LayerNorm + Linear head reads (model.forward's 2nd return). D = 256. Weights via
	Learner.load_checkpoint_best(as_all_state=False, param_frozen=True), as lineareval does.
	Usage: python sarssl_pemb.py <tag> <pretrain dir>   -> exp/cue_atlas/pemb_<tag>_spatial_train.npy """
import os, sys, time
import numpy as np, soundfile, torch
sys.path.insert(0, os.path.expanduser('~/SAC-SAR-SSL/code')); sys.path.append(os.path.expanduser('~/sac-ssamba/src'))  # data_paths
import model as at_model
import learner as at_learner
from data_paths import remap_wav_path
D = '/scratch200/yotams2/SAC-SAR-SSL/exp/cue_atlas'
TAG, CKPT_DIR = sys.argv[1], sys.argv[2]
torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))
torch.manual_seed(0)
fs, T, win_len, nfft, shift = 16000, 4.112, 512, 512, 0.5  # run_downstream.py settings
nf = nfft // 2
nt = int((T * fs - win_len * (1 - shift)) / (win_len * shift))
net = at_model.SARSSL(sig_shape=(nf, nt, 2, 2), pretrain=False, device='cpu', downstream_token='all', downstream_head='mlp',
	downstream_embed='spat', downstream_dlabel=1, spec_dembed=512, spat_dembed=256, spectral_enc_input='all',
	hierarchical=False, split_spatial_encoder=False, diff_feat_selection=False)
lrn = at_learner.STFTLearner(net, win_len=win_len, win_shift_ratio=shift, nfft=nfft, fre_used_ratio=1, fs=fs, task='TDOA', ch_mode='M')
lrn.cpu()
# check every spatial-encoder weight is in the checkpoint (the generic loader only asserts > 1 matched key)
ck = torch.load(f'{CKPT_DIR}/best_model.tar', map_location='cpu')['model']
need = [k for k in net.state_dict() if k.startswith('spat_encoder.')]
miss = [k for k in need if k not in ck]
assert not miss, f'spatial-encoder keys missing from checkpoint: {miss[:5]}'
lrn.load_checkpoint_best(checkpoints_dir=CKPT_DIR, as_all_state=False, param_frozen=True)
sd = net.state_dict()
assert all(torch.equal(sd[k], ck[k].to(sd[k].dtype)) for k in need), 'spatial-encoder weights not loaded'
print(f'[{TAG}] {CKPT_DIR}: {len(need)} spat_encoder tensors loaded and verified; nf {nf} nt {nt}', flush=True)
net.eval()
ids = [str(i) for i in np.load(f'{D}/feats_spatial_train.npz', allow_pickle=True)['ids']]
SMOKE = int(os.environ.get('SARSSL_SMOKE_N', '0'))
if SMOKE:
	ids = ids[:SMOKE]
out, t0 = [], time.time()
with torch.no_grad():
	for b in range(0, len(ids), 32):
		xs = []
		for pth in ids[b:b + 32]:
			x, sr = soundfile.read(remap_wav_path(pth), dtype='float32')
			assert sr == fs and x.ndim == 2 and x.shape[0] == int(T * fs), (sr, x.shape)
			xs.append(x[:, :2])
		inp = lrn.data_preprocess(torch.from_numpy(np.stack(xs)))[0]  # (nb, 2, nf, nt, 2)
		assert inp.shape[1:] == (2, nf, nt, 2), inp.shape
		_, z, _ = net(inp)
		out.append(z.float().numpy())
		if b % 640 == 0:
			print(f'  {b + len(xs)}/{len(ids)} ({time.time() - t0:.0f}s)', flush=True)
Z = np.concatenate(out).astype(np.float32)
assert Z.shape == (len(ids), 256) and np.isfinite(Z).all(), Z.shape
print(f'[{TAG}] embedding std: min {Z.std(0).min():.3g} median {np.median(Z.std(0)):.3g}; dims with std 0: {(Z.std(0) == 0).sum()}', flush=True)
np.save(f'{D}/pemb_{TAG}_spatial_train' + ('_smoke' if SMOKE else '') + '.npy', Z)
print(f'[saved] pemb_{TAG}_spatial_train {Z.shape} in {time.time() - t0:.0f}s', flush=True)
