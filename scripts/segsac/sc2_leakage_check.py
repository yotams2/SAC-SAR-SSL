"""SC2 in-domain branch leakage check (Yotam 2026-12-09; clipsc2 / c4sc2 / c2sc2). CPU, read-only, needs /moshe-data.
(a) The pretraining tar (sc2_simu_pretrain.tar: pretrain/ + preval/) vs the OFFICIAL Speech Commands v0.02 lists, read from
    the original archive: train = all keyword wavs - validation_list - testing_list. Mapping rendered clip -> original file
    = the sac-ssamba manifests speechcommands_spatial_<stage>.json (wav stem -> orig_rel_path), cross-checked against the
    per-clip *_info.npz where they carry the original path.
(d) The probe draws (pretrain_probe.draw_subsets, binaural, the standard arguments): SC2 ref / query vs the pretraining
    audio; SID (VoxCeleb1) and ER (IEMOCAP) ref / query vs the SC2 pretraining audio: shared source files, speaker
    namespaces, and shared simulated room geometries (room + array + source)."""
import io, json, os, sys, tarfile
import numpy as np

ARCH = '/moshe-data/blaufer-data/yotams2/data/speech_commands_v0.02.tar.gz'
S = '/scratch200/yotams2/sac-ssamba/data'
TAR = '/scratch200/yotams2/SAC-SAR-SSL/data/MicSig/sc2_simu_pretrain.tar'
OK = True
def check(cond, msg):
	global OK
	OK &= bool(cond); print(('  [ok] ' if cond else '  [FAIL] ') + msg, flush=True)

# ---- official lists from the archive
allw, lists = set(), {}
with tarfile.open(ARCH, 'r|gz') as t:
	for m in t:
		n = m.name[2:] if m.name.startswith('./') else m.name
		if n in ('validation_list.txt', 'testing_list.txt'):
			lists[n] = [l.strip() for l in t.extractfile(m).read().decode().splitlines() if l.strip()]
		elif m.isfile() and n.endswith('.wav') and not n.startswith('_background_noise_'):
			allw.add(n)
val, test = set(lists['validation_list.txt']), set(lists['testing_list.txt'])
train = allw - val - test
print(f'[official] archive keyword wavs {len(allw)}; validation_list {len(lists["validation_list.txt"])} ({len(val)} unique); '
	  f'testing_list {len(lists["testing_list.txt"])} ({len(test)} unique); train = rest {len(train)}; val & test {len(val & test)}', flush=True)

# ---- rendered stages (manifests) vs official
man = {}
for st in ('pretrain', 'preval', 'pretest'):
	d = json.load(open(f'{S}/speechcommands_spatial_{st}.json'))['data']
	man[st] = {int(os.path.basename(r['wav'])[:-4]): r['orig_rel_path'] for r in d}
	o = set(man[st].values())
	print(f'[rendered {st}] {len(man[st])} clips, {len(o)} unique source files; in official train {len(o & train)}, '
		  f'validation {len(o & val)}, test {len(o & test)}', flush=True)
check(set(man['pretrain'].values()) == train, 'rendered pretrain = official TRAIN exactly')
check(set(man['preval'].values()) == val, 'rendered preval = official VALIDATION exactly')
check(set(man['pretest'].values()) == test, 'rendered pretest = official TEST exactly')

# ---- the pretraining tar's members
idx = json.load(open(TAR + '.index.json'))
mem = {st: {int(os.path.basename(k)[:-4]) for k in idx if k.startswith(st + '/') and k.endswith('.wav') and not k.endswith('_dp.wav')}
	   for st in ('pretrain', 'preval', 'pretest')}
other = [k for k in idx if not k.endswith('.wav')]
print(f'[tar] wav members pretrain {len(mem["pretrain"])}, preval {len(mem["preval"])}, pretest {len(mem["pretest"])}; non-wav members {len(other)} (e.g. {other[:2]})', flush=True)
check(mem['pretrain'] == set(man['pretrain']) and mem['preval'] == set(man['preval']) and not mem['pretest'], 'tar members = rendered pretrain + preval clip ids; no pretest')
pre_src = {man['pretrain'][i] for i in mem['pretrain']}; val_src = {man['preval'][i] for i in mem['preval']}
check(not ((pre_src | val_src) & test), f'no official TEST file in the tar ({len((pre_src | val_src) & test)})')
print(f'[tar] gradient (training) audio = pretrain/ only: {len(pre_src)} files, all official TRAIN: {pre_src <= train}; '
	  f'preval/ ({len(val_src)} official VALIDATION files) = the trainer\'s validation loss only', flush=True)

# ---- per-clip info cross-check of the stem -> source mapping
rng = np.random.default_rng(20261209)
for st, n in (('pretrain', 3000), ('preval', 3000), ('pretest', 1000)):
	ids = sorted(man[st]); pick = rng.choice(ids, min(n, len(ids)), replace=False)
	z0 = np.load(f'{S}/SpeechCommands/simu/{st}/{ids[0]}_info.npz', allow_pickle=True)
	key = next((k for k in ('orig_rel_path', 'metadata', 'src_meta') if k in z0.files), None)
	if key is None:
		print(f'[info] {st}: *_info.npz keys {z0.files}: no source path stored, cross-check skipped', flush=True); continue
	bad = 0
	for i in pick:
		v = np.load(f'{S}/SpeechCommands/simu/{st}/{i}_info.npz', allow_pickle=True)[key]
		v = v.item() if v.shape == () else v
		v = v.get('orig_rel_path') if isinstance(v, dict) else str(np.ravel(v)[0])
		bad += v != man[st][int(i)]
	check(bad == 0, f'{st}: manifest source == *_info.npz {key} on {len(pick)} random clips ({bad} mismatches)')

# ---- probe draws (standard binaural arguments, as split_disjoint_check)
sys.path.insert(0, os.path.expanduser('~/sac-ssamba/src')); sys.path.insert(0, os.path.expanduser('~/sac-ssamba/src/binaural_dual_stream_sac'))
import pretrain_probe as pp
jobs = pp.draw_subsets(S, pp.DEFAULT_LABEL_CSV, ('sc2', 'sid', 'iemocap'), 'binaural', 0, 30, 200, 8, 4, None, pp.DEFAULT_IEMOCAP_META, 1, 250)
stage_of = lambda p: next(s for s in ('pretrain', 'preval', 'pretest') if f'/{s}/' in p)
ref, query, _ = jobs['sc2']
for part, items in (('ref', ref), ('query', query)):
	keys = [(stage_of(p), int(os.path.basename(p)[:-4])) for p, _ in items]
	src = [man[s][i] for s, i in keys]
	in_tar_train = sum(s == 'pretrain' and i in mem['pretrain'] for s, i in keys)
	in_tar_val = sum(s == 'preval' and i in mem['preval'] for s, i in keys)
	print(f'[probe sc2 {part}] {len(items)} clips, stages {dict(zip(*np.unique([s for s, _ in keys], return_counts=True)))}; '
		  f'source files in official train {sum(x in train for x in src)}, val {sum(x in val for x in src)}, test {sum(x in test for x in src)}; '
		  f'identical rendered clip in the pretraining tar: train part {in_tar_train}, val part {in_tar_val}', flush=True)
	if part == 'query':
		check(in_tar_train + in_tar_val == 0 and all(x in test for x in src), 'SC2 probe QUERY = official TEST only, none in the pretraining tar')

# SC2 speakers: query-speaker overlap with the pretraining audio (official SC2 splits are speaker-disjoint by design)
spk = lambda rel: os.path.basename(rel).split('_nohash_')[0]
q_spk = {spk(man[stage_of(p)][int(os.path.basename(p)[:-4])]) for p, _ in query}
check(not (q_spk & {spk(x) for x in pre_src | val_src}), f'SC2 query speakers ({len(q_spk)}) absent from the pretraining audio ({len({spk(x) for x in pre_src | val_src})} speakers)')

# ---- SID / ER vs the SC2 pretraining audio
r6 = lambda a: tuple(np.round(np.asarray(a, dtype=float).ravel(), 6))
def geo(c):
	src = np.asarray(c['src_traj_pts'], dtype=float); src = src.reshape(-1, 3)[0] if src.ndim < 3 else src[0, :, 0]
	return (r6(list(np.ravel(c['room_sz'])) + [float(np.ravel(c['T60_specify'])[0])]), r6(c['array_pos']), r6(src))
cfg = lambda ds, sub, st: np.load(f'{S}/{ds}/{sub}/{st}/all_info.npz', allow_pickle=True)['cfgs']
sc2_geo = {geo(c) for st in ('pretrain', 'preval') for c in cfg('SpeechCommands', 'simu', st)}
sc2_room = {g[0] for g in sc2_geo}
sc2_names = {os.path.basename(x) for x in pre_src | val_src}
for task, ds, sub in (('sid', 'VoxCeleb1', 'simu'), ('iemocap', 'IEMOCAP', 'simu_v2')):
	ref, query, n = jobs[task]
	cache = {}
	for part, items in (('ref', ref), ('query', query)):
		g, names = [], []
		for p, _ in items:
			st = stage_of(p); i = int(os.path.basename(p)[:-4])
			if st not in cache: cache[st] = cfg(ds, sub, st)
			g.append(geo(cache[st][i]))
		sh_rir = sum(x in sc2_geo for x in g); sh_room = sum(x[0] in sc2_room for x in g)
		print(f'[probe {task} {part}] {len(items)} clips ({n} classes), stages {dict(zip(*np.unique([stage_of(p) for p, _ in items], return_counts=True)))}; '
			  f'same simulated room as an SC2 pretraining clip {sh_room}, same room + array + source (identical RIR geometry) {sh_rir}', flush=True)
	print(f'[probe {task}] source corpus {ds} (no SC2 file can be one of its files; SC2 speaker ids are anonymous hashes, '
		  f'{ds} ids {"idNNNNN celebrities" if task == "sid" else "IEMOCAP session actors"}: no shared namespace)', flush=True)
print('[leakage check] ' + ('PASS' if OK else 'FAIL (see [FAIL] lines)'), flush=True)
