"""Data-scaling curve (Yotam 2026-12-08 23:25; decisions b005523): nested stratified subsets of the 1x pretraining clips.
1x = simu_pretrain.tar pretrain/ clips 0..49,999 (the clips ipd16_sac / ipd16_nosac trained on; one room per clip).
Strata = quantile cells over the 1x clips: T60 (4) x room volume (3) x source-array distance (3) x source azimuth around the
array, room frame (4 x 90 deg) = 144 cells. Per cell one seeded permutation (default_rng(20261208)); 1/2 = first a50 clips,
1/4 = first a25 <= a50 (largest-remainder allocation to exactly 25,000 / 12,500) -> 1/4 c 1/2 c 1x by construction.
Writes <out>/1x_d50.txt, 1x_d25.txt (clip ids, ascending) + subsets_report.json. CPU only."""
import json, os, pickle, sys
import numpy as np
from scipy.stats import ks_2samp

CACHE = '/scratch200/yotams2/SAC-SAR-SSL/exp/_diag/simu_pretrain_clip_info.pkl'  # per-clip *_info.npz of the 1x tar (12-02)
OUT = sys.argv[1]
SEED, N1X, SIZES = 20261208, 50000, {'d50': 25000, 'd25': 12500}
os.makedirs(OUT, exist_ok=True)

items = sorted(pickle.load(open(CACHE, 'rb'))['pretrain'], key=lambda t: t[0])
ids = np.array([i for i, _ in items])
# the 1x clips = the tar's 50,000 pretrain/*.wav (ids not contiguous: 1, 3, 4, 17, ... 348,599); the trainer maps ids by wav stem
tix = json.load(open('/scratch200/yotams2/SAC-SAR-SSL/data/MicSig/simu_pretrain.tar.index.json'))
tar_ids = sorted(int(os.path.basename(n)[:-4]) for n in tix if n.startswith('pretrain/') and n.endswith('.wav') and not n.endswith('_dp.wav'))
assert len(ids) == N1X == len(tar_ids) and ids.tolist() == tar_ids, (len(ids), len(tar_ids))
c0 = items[0][1]
print('[info] keys:', {k: np.shape(v) for k, v in c0.items()}, flush=True)

def first_pt(c):
	p = np.asarray(c['src_traj_pts'], dtype=float)
	return p.reshape(-1, 3)[0] if p.ndim < 3 else p[0, :, 0] if p.shape[1] == 3 else p.reshape(-1, 3)[0]

V = {k: [] for k in ('T60', 'volume', 'distance', 'azimuth', 'elevation', 'room_x', 'room_y', 'room_z', 'array_z', 'src_z')}
spk, utt = [], []
for _, c in items:
	rs = np.ravel(c['room_sz']).astype(float); arr = np.asarray(c['array_pos'], dtype=float).reshape(-1, 3).mean(0); src = first_pt(c)
	d = src - arr
	V['T60'].append(float(np.ravel(c['T60_specify'])[0])); V['volume'].append(float(np.prod(rs)))
	V['distance'].append(float(np.linalg.norm(d))); V['azimuth'].append(float(np.degrees(np.arctan2(d[1], d[0])) % 360))
	V['elevation'].append(float(np.degrees(np.arctan2(d[2], np.linalg.norm(d[:2])))))
	V['room_x'].append(rs[0]); V['room_y'].append(rs[1]); V['room_z'].append(rs[2]); V['array_z'].append(arr[2]); V['src_z'].append(src[2])
	for k in ('TDOA', 'DRR', 'C50', 'T60_edc', 'array_rotate_azi'):  # extra balance checks (report only, not strata)
		V.setdefault(k, []).append(float(np.ravel(c[k])[0]) if k in c else np.nan)
	spk.append(int(np.ravel(c['src_idx'])[0]) if 'src_idx' in c else -1)
	un = next((k for k in ('src_name', 'src_file', 'src_path', 'utt', 'src_utt') if k in c), None)
	utt.append(str(np.ravel(c[un])[0]) if un else None)
V = {k: np.asarray(v) for k, v in V.items()}

def qbin(x, n):
	e = np.quantile(x, np.linspace(0, 1, n + 1)[1:-1]); return np.searchsorted(e, x, side='right')
cell = ((qbin(V['T60'], 4) * 3 + qbin(V['volume'], 3)) * 3 + qbin(V['distance'], 3)) * 4 + (V['azimuth'] // 90).astype(int).clip(0, 3)
for nm, b in (('T60', qbin(V['T60'], 4)), ('volume', qbin(V['volume'], 3)), ('distance', qbin(V['distance'], 3)), ('azimuth', (V['azimuth'] // 90).astype(int).clip(0, 3))):
	print(f'[strata] {nm}: clips per bin {np.bincount(b).tolist()}', flush=True)
cells = np.unique(cell); cnt = np.array([(cell == c).sum() for c in cells])
print(f'[strata] {len(cells)} non-empty cells of 144; clips per cell min {cnt.min()} median {int(np.median(cnt))} max {cnt.max()}', flush=True)

def alloc(n, total, cap=None):
	q = n * total / n.sum(); a = np.floor(q).astype(int)
	if cap is not None: a = np.minimum(a, cap)
	order = np.argsort(-(q - np.floor(q)), kind='stable')
	k = total - a.sum()
	for i in order:
		if k == 0: break
		if a[i] < (cap[i] if cap is not None else n[i]): a[i] += 1; k -= 1
	assert a.sum() == total; return a

a50 = alloc(cnt, SIZES['d50']); a25 = alloc(cnt, SIZES['d25'], cap=a50)
rng = np.random.default_rng(SEED)
sel = {'d50': [], 'd25': []}
for c, n50, n25 in zip(cells, a50, a25):
	m = ids[cell == c]; p = m[rng.permutation(len(m))]
	sel['d50'] += p[:n50].tolist(); sel['d25'] += p[:n25].tolist()
S = {k: np.sort(np.asarray(v)) for k, v in sel.items()}
P = {k: np.searchsorted(ids, v) for k, v in S.items()}  # positions in the 1x arrays (ids sorted)
assert len(S['d50']) == 25000 and len(S['d25']) == 12500 and set(S['d25']) <= set(S['d50']) and len(set(S['d50'])) == 25000

rep = {'seed': SEED, 'source': CACHE, 'n_cells': int(len(cells)), 'cell_size_min_med_max': [int(cnt.min()), int(np.median(cnt)), int(cnt.max())],
	   'nested_d25_in_d50': True, 'sizes': {k: int(len(v)) for k, v in S.items()}, 'ks_vs_1x': {}, 'summary': {}}
for k, s in P.items():
	rep['ks_vs_1x'][k] = {v: dict(zip(('stat', 'p'), map(float, ks_2samp(V[v][s][np.isfinite(V[v][s])], V[v][np.isfinite(V[v])])))) for v in V}
	rep['summary'][k] = {v: [float(np.nanmean(V[v][s])), float(np.nanstd(V[v][s]))] for v in V}
	sp = np.asarray(spk)[s]
	rep['summary'][k]['unique_wsj0_speakers'] = int(len(set(sp.tolist())))
	if utt[0] is not None: rep['summary'][k]['unique_source_files'] = int(len(set(np.asarray(utt, dtype=object)[s].tolist())))
	with open(f'{OUT}/1x_{k}.txt', 'w') as f: f.write('\n'.join(map(str, S[k].tolist())) + '\n')
rep['summary']['1x'] = {v: [float(np.nanmean(V[v])), float(np.nanstd(V[v]))] for v in V}
rep['summary']['1x']['unique_wsj0_speakers'] = int(len(set(spk)))
if utt[0] is not None: rep['summary']['1x']['unique_source_files'] = int(len(set(utt)))
json.dump(rep, open(f'{OUT}/subsets_report.json', 'w'), indent=1)
for k in S:
	worst = max(rep['ks_vs_1x'][k].items(), key=lambda kv: kv[1]['stat'])
	print(f'[{k}] {len(S[k])} clips; max KS vs 1x {worst[0]} D={worst[1]["stat"]:.4f} p={worst[1]["p"]:.3f}; speakers {rep["summary"][k]["unique_wsj0_speakers"]}'
		  + (f'; source files {rep["summary"][k]["unique_source_files"]}' if 'unique_source_files' in rep['summary'][k] else ''), flush=True)
print(f'[1x] speakers {rep["summary"]["1x"]["unique_wsj0_speakers"]}', flush=True)
print('[select] PASS', flush=True)
