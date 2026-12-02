""" B2 dry-run checks (12-02): the trainer's cached cue table == online cues (fresh computation, first 512 clips) and ==
	the B1 table; the saved permutation reproduces the table the trainer used; effective neighbours of the shuffled
	targets (trainer permutation) vs unshuffled, same batches as B1 (sac_cue_table.py). argv: tar, shuf exp dir. """
import math, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.expanduser('~/SAC-SAR-SSL/code'))
import ssamba_spatial_pretrain as P
tar, d = sys.argv[1], sys.argv[2]
T = np.load(os.path.join(d, 'sac_cue_table_pretrain.npy'))
perm = np.load(os.path.join(d, 'sac_shuffle_perm_pretrain.npy'))
print('[check] table', T.shape, 'perm', perm.shape, 'fixed points', int((perm == np.arange(len(perm))).sum()),
	  'is permutation', bool((np.sort(perm) == np.arange(len(perm))).all()))
tp = torch.randperm(len(T), generator=torch.Generator().manual_seed(20261202)).numpy()
print('[check] perm == randperm(seed 20261202):', bool((tp == perm).all()))
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
ds = P.TarMicSigDataset(tar, 'pretrain', 512)
stft_mod = P.at_module.STFT(win_len=P.WIN_LEN, win_shift_ratio=P.WIN_SHIFT_RATIO, nfft=P.NFFT).to(dev)
with torch.no_grad():
	sig = torch.stack([torch.from_numpy(ds[i]) for i in range(512)]).to(dev)
	on = []
	for s in sig.split(128):  # training batch size
		_, reim = P.stft_reim(stft_mod, s)
		f = P.at_module.spatial_features_from_stft(torch.view_as_complex(reim.contiguous()), sample_rate=P.FS)
		on.append(torch.stack([f[k].float() for k in P.SAC_FEATURES], 1).cpu())
on = torch.cat(on).numpy()
err = np.abs(on - T[:512]) / (np.abs(T[:512]).mean(0) + 1e-12)
print('[check] online (bs 128) vs table rows 0-511: max rel err per cue', np.round(err.max(0), 7).tolist())
for b1 in ('/scratch200/yotams2/SAC-SAR-SSL/exp/_diag/sac_cues/cues_pretrain.npy', '/scratch200/yotams2/SAC-SAR-SSL/exp/_diag/sac_cues_cpu/cues_pretrain.npy'):
	if os.path.exists(b1):
		B1 = np.load(b1)
		print(f'[check] vs B1 table {b1}: max rel err per cue', np.round((np.abs(B1 - T) / (np.abs(T).mean(0) + 1e-12)).max(0), 7).tolist())
STATS = {'coherence_low': (0.817909, 0.067358), 'coherence_mid': (0.514616, 0.135593), 'coherence_high': (0.355603, 0.071664),
		 'gcc_phat_max': (0.154874, 0.062656), 'tdoa': (0.000016, 0.000212)}
mu = np.array([STATS[k][0] for k in P.SAC_FEATURES]); sd = np.array([STATS[k][1] for k in P.SAC_FEATURES])
Z = np.clip((T - mu) / (3 * sd + 1e-6), -1, 1)
rng = np.random.default_rng(0); N, B = len(T), 128
batches = [rng.permutation(N)[:B] for _ in range(200)]
off = ~np.eye(B, dtype=bool)
def eff(C):
	H = []
	for b in batches:
		c = C[b].astype(np.float64); dd = np.sqrt(((c[:, None] - c[None]) ** 2).sum(-1))
		w = np.exp(-(dd / 0.613) ** 2) * off; wn = w / (w.sum(1, keepdims=True) + 1e-8)
		H.append(-(wn * np.log(wn + 1e-12)).sum(1))
	H = np.concatenate(H); E = np.exp(H)
	return f'eff mean {E.mean():.1f} p10 {np.percentile(E, 10):.1f} p90 {np.percentile(E, 90):.1f} / {B - 1}; H {H.mean():.3f} vs log(B-1) {math.log(B - 1):.3f}'
print('[check] unshuffled:', eff(Z))
print('[check] shuffled  :', eff(Z[perm]))
print('[check] clip 0 trains with the cues of clip', int(perm[0]), '; table row equal:', bool((Z[perm][0] == Z[perm[0]]).all()))
