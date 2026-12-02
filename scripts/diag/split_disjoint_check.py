"""Split-disjointness check (Yotam 2026-12-02 20:25, data-scaling track §1; CPU only, nothing changed).
Pretraining set unpaired-4s v1 (MicSig/simu_pretrain.tar: pretrain / preval / pretest, per-clip *_info.npz) vs every
probe set: spatial MicSig/simu_ds/{train,val,test} (TDOA / T60 / DRR / C50 / ABS) and the binaural speech probes
(sac-ssamba SpeechCommands / VoxCeleb1 / IEMOCAP simu_v2 all_info.npz, all stages, plus the clips the probes use).
Counts per pair: shared rooms (room size + T60), shared array positions, shared source positions, shared
room + array + source (= identical RIR geometry), shared RIR seeds where the seed is known, shared WSJ0 speaker
indices (src_idx; same WSJ0 split only)."""
import io, json, os, sys, tarfile
from collections import defaultdict
import numpy as np
X = '/scratch200/yotams2/SAC-SAR-SSL/data/MicSig'; S = '/scratch200/yotams2/sac-ssamba/data'
r6 = lambda a: tuple(np.round(np.asarray(a, dtype=float).ravel(), 6))
def keys(c):
	room = r6(list(np.ravel(c['room_sz'])) + [float(np.ravel(c['T60_specify'])[0])])
	arr = r6(c['array_pos']); src = r6(np.asarray(c['src_traj_pts'], dtype=float).reshape(-1, 3)[0] if np.asarray(c['src_traj_pts']).ndim == 3 else c['src_traj_pts'])
	return room, arr, src
SETS = {}  # name -> dict(room=set, arr=set, src=set, rir=set, seed=set, spk=(split, set))
def add(name, cfg_iter, seed_base=None, wsj_split=None):
	d = dict(room=set(), arr=set(), src=set(), rir=set(), seed=set(), spk=set(), n=0, wsj=wsj_split)
	for idx, c in cfg_iter:
		room, arr, src = keys(c); d['room'].add(room); d['arr'].add(arr); d['src'].add(src); d['rir'].add((room, arr, src)); d['n'] += 1
		if seed_base is not None and idx is not None: d['seed'].add(seed_base + idx)
		if 'src_idx' in c and wsj_split: d['spk'].add(int(np.ravel(c['src_idx'])[0]))
	SETS[name] = d; print(f'[load] {name}: {d["n"]} clips, {len(d["room"])} rooms, {len(d["rir"])} geometries', flush=True)

# 1x pretraining set: stream the tar, keep only the info members
stages = defaultdict(list)
CACHE = '/scratch200/yotams2/SAC-SAR-SSL/exp/_diag/simu_pretrain_clip_info.pkl'
import pickle
if os.environ.get('SKIP_TAR'):
	stages = {}
elif os.path.exists(CACHE):
	stages = pickle.load(open(CACHE, 'rb'))
else:
	with open(f'{X}/simu_pretrain.tar', 'rb') as f:
		t = tarfile.open(fileobj=f, mode='r|')
		for m in t:
			if m.name.endswith('_info.npz') and not os.path.basename(m.name).startswith('all_info'):
				st, fn = m.name.split('/'); z = np.load(io.BytesIO(t.extractfile(m).read()), allow_pickle=True)
				stages[st].append((int(fn.split('_')[0]), {k: z[k] for k in z.files}))
	os.makedirs(os.path.dirname(CACHE), exist_ok=True); pickle.dump(dict(stages), open(CACHE, 'wb'))
print('[load] 1x tar info: ' + ', '.join(f'{k} {len(v)}' for k, v in stages.items()), flush=True)
SEED = {'pretrain': 1, 'preval': int(2e6), 'pretest': int(3e6)}
WSJ = {'pretrain': 'tr', 'preval': 'dt', 'pretest': 'et'}
for st, items in stages.items():
	add(f'1x/{st}', items, SEED[st], WSJ[st])

# spatial probe sets (gen_simu_certain_room: seeds 4e6 / 5e6 / 6e6 + room_idx*rir_num + rir_idx; WSJ0 tr / dt / et)
for st, wsj in (('train', 'tr'), ('val', 'dt'), ('test', 'et')):
	z = np.load(f'{X}/simu_ds/{st}/all_info.npz', allow_pickle=True); cfgs = z['cfgs'].item() if z['cfgs'].shape == () else z['cfgs']
	items = [(None, c) for r in cfgs.values() for c in r] if isinstance(cfgs, dict) else [(None, c) for c in cfgs]
	add(f'spatial/{st}', items, None, wsj)
	# per-clip info for src_idx (signals): read the R*/k_info.npz of each room
	d = SETS[f'spatial/{st}']; n = 0
	for r in sorted(os.listdir(f'{X}/simu_ds/{st}')):
		if not r.startswith('R'): continue
		for fn in os.listdir(f'{X}/simu_ds/{st}/{r}'):
			if fn.endswith('_info.npz'):
				z2 = np.load(f'{X}/simu_ds/{st}/{r}/{fn}', allow_pickle=True)
				d['spk'].add(int(np.ravel(z2['src_idx'])[0])); room, arr, src = keys(z2); d['room'].add(room); d['arr'].add(arr); d['src'].add(src); d['rir'].add((room, arr, src)); n += 1
	print(f'[load] spatial/{st}: +{n} signal clips -> {len(d["room"])} rooms, {len(d["rir"])} geometries, {len(d["spk"])} speaker idx', flush=True)

# speech probes (sac-ssamba): idx = position in cfgs, seed = stage seed + idx (gen_simu_* : same code / ranges / seeds)
for ds, sub in (('SpeechCommands', 'simu'), ('VoxCeleb1', 'simu'), ('IEMOCAP', 'simu_v2')):
	for st in ('pretrain', 'preval', 'pretest'):
		z = np.load(f'{S}/{ds}/{sub}/{st}/all_info.npz', allow_pickle=True); cfgs = z['cfgs']
		add(f'speech/{ds}/{st}', enumerate(cfgs), SEED[st], None)

# clips the speech probes actually use (binaural draw; pretrain_probe.draw_subsets), mapped to cfg idx via wav stem
sys.path.insert(0, os.path.expanduser('~/sac-ssamba/src')); sys.path.insert(0, os.path.expanduser('~/sac-ssamba/src/binaural_dual_stream_sac'))
import pretrain_probe as pp
jobs = pp.draw_subsets(S, pp.DEFAULT_LABEL_CSV, ('sc2', 'sid', 'iemocap'), 'binaural', 0, 30, 200, 8, 4, None, pp.DEFAULT_IEMOCAP_META, 1, 250)
dsname = {'sc2': 'SpeechCommands', 'sid': 'VoxCeleb1', 'iemocap': 'IEMOCAP'}
cache = {}
for task, (ref, query, _) in jobs.items():
	for part, items in (('ref', ref), ('query', query)):
		sel = []
		for p, _ in items:
			st = next(s for s in ('pretrain', 'preval', 'pretest') if f'/{s}/' in p); i = int(os.path.basename(p).split('.')[0])
			sub = 'simu_v2' if task == 'iemocap' else 'simu'; k = (task, st)
			if k not in cache: cache[k] = np.load(f'{S}/{dsname[task]}/{sub}/{st}/all_info.npz', allow_pickle=True)['cfgs']
			sel.append((i, cache[k][i], st))
		d = dict(room=set(), arr=set(), src=set(), rir=set(), seed=set(), spk=set(), n=0, wsj=None)
		for i, c, st in sel:
			room, arr, src = keys(c); d['room'].add(room); d['arr'].add(arr); d['src'].add(src); d['rir'].add((room, arr, src)); d['seed'].add(SEED[st] + i); d['n'] += 1
		SETS[f'probe-used/{task}/{part}'] = d
print()
print('| pretraining | probe set | rooms | array pos | source pos | room+array+source | RIR seeds | WSJ0 speakers |')
print('|---|---|---|---|---|---|---|---|')
for a in [k for k in SETS if k.startswith('1x/')]:
	for b in [k for k in SETS if not k.startswith('1x/')]:
		A, B = SETS[a], SETS[b]
		spk = (len(A['spk'] & B['spk']) if A['wsj'] and A['wsj'] == B['wsj'] else ('0 (other split)' if B['wsj'] else '0 (other corpus)'))
		seeds = len(A['seed'] & B['seed']) if B['seed'] else 'n/a (seeds ≥ 4e6)'
		print(f'| {a} ({A["n"]}) | {b} ({B["n"]}) | {len(A["room"] & B["room"])} | {len(A["arr"] & B["arr"])} | {len(A["src"] & B["src"])} | {len(A["rir"] & B["rir"])} | {seeds} | {spk} |')
print('\nWSJ0 speaker indices used: ' + ', '.join(f'{k} {len(v["spk"])}' for k, v in SETS.items() if v['spk']))

# ---- NEW_META=<tar>.meta.npz (2x data track, Yotam 12-02 21:20 seed rule): the new set vs EVERY existing set
# (1x stages, spatial + speech probes, probe-used clips, paired v2 (= v1 scenes; archived on moshe), unpaired8).
NEW = os.environ.get('NEW_META')
if NEW:
	def meta_items(path):
		# load each array ONCE (indexing the lazy NpzFile per clip re-reads the array, and numeric rows kept as views pin a
		# full copy each: 50,000 copies OOM-killed geom_2x 23884542 / 23885565 at 16 / 64 GB); rows copied, logic unchanged
		m = np.load(path, allow_pickle=True)
		keys = ('room_sz', 'T60_specify', 'array_pos', 'src_traj_pts')
		arr = {k: m[k] for k in keys}; clip = m['clip']
		return [(int(clip[i]), {k: np.array(arr[k][i], copy=True) for k in keys}) for i in range(len(clip))]
	add('NEW', meta_items(NEW))
	for name, path in (('paired_v1', f'{X}/simu_paired_pretrain.tar.meta.npz'), ('paired_v2', '/moshe-data/blaufer-data/yotams2/SAC-SAR-SSL/data/MicSig/archive_2026-12-02/simu_paired_pretrain_v2.tar.meta.npz'),
					   ('unpaired8', f'{X}/simu_unpaired8_pretrain.tar.meta.npz')):
		add(name, meta_items(path))
	print('\n| new set | other set | rooms | array pos | source pos | room+array+source |\n|---|---|---|---|---|---|')
	A = SETS['NEW']; tot = 0
	for b in [k for k in SETS if k != 'NEW']:
		B = SETS[b]; v = [len(A[x] & B[x]) for x in ('room', 'arr', 'src', 'rir')]; tot += sum(v)
		print(f'| NEW ({A["n"]}) | {b} ({B["n"]}) | ' + ' | '.join(map(str, v)) + ' |')
	print(f'\n[NEW] within-set: {A["n"]} clips, {len(A["room"])} rooms, {len(A["rir"])} geometries')
	print('[NEW] GEOMETRY CHECK ' + ('PASS: 0 shared rooms / positions / geometries with every set' if tot == 0 else f'FAIL: {tot} shared items'))
