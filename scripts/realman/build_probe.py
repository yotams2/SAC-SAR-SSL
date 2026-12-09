"""RealMAN pilot step 2 data (decisions 2026-12-09 08:08 + labels-only exclusion 15:15): the frozen TDOA probe set, pair 9-13.
Clean recorded speech (no added noise; the recordings' own ambient noise only), one CENTRED 4.112-s crop per static
utterance >= 4.112 s (the length every model in the probe reads, incl. the SAR-SSL CCSR wrapper, which needs exactly 4.112 s).
splits (one tar, members <split>/<i>.wav + meta.jsonl):
  train    official TRAIN utterances of the training scenes; up to N_TRAIN clips (seeded, stratified by scene)
  val      official VAL utterances of the training scenes (all)
  test     official TEST utterances of the 7 held-out test scenes (all)  -> the rules
  test_ctx official TEST utterances of Car-Gasoline (context only; no position labels)
label-invalid clips (step 0b, Yotam 15:15) are excluded from train / val: Car-Electric, Car-Gasoline, Gym session P0011.
label = tdoa_s from the staged shard meta (geometric TDOA of 9-13 from camera az / el / dist; our convention, > 0 when mic 9
is nearer). Car-Gasoline (el / dist = -10000 sentinel): label = far-field, el 0, az + 180 deg (the mapping that fits half of
its clips at step 0b) -> flagged unreliable, context only.
usage: python build_probe.py SHARD_DIR OUT_TAR [N_TRAIN 6000] [SEED 20261210]
"""
import io, json, math, os, sys, tarfile
import numpy as np
import soundfile as sf

FS, NS = 16000, 65792
TEST7 = {'BadmintonCourt2', 'OfficeRoom2', 'UndergroundParking2', 'BasketballCourt1', 'Library', 'Classroom3', 'LivingRoom5'}
CTX = {'Car-Gasoline'}
BAD_SCENES = {'Car-Electric', 'Car-Gasoline'}
BAD_STEM = ('_GYM_P0011_',)


def label_ok(scene, stem):
	return scene not in BAD_SCENES and not any(k in stem for k in BAD_STEM)


def shard_items(path):
	with tarfile.open(path) as tf:
		meta = None
		wav = {}
		for m in tf:
			b = tf.extractfile(m).read()
			if m.name == 'meta.jsonl':
				meta = [json.loads(l) for l in b.decode().splitlines() if l.strip()]
			else:
				wav[m.name[:-4]] = b
	return meta, wav


def main(shard_dir, out_tar, n_train=6000, seed=20261210):
	n_train, seed = int(n_train), int(seed)
	rng = np.random.default_rng(seed)
	pools = {'train': [], 'val': [], 'test': [], 'test_ctx': []}
	excl = {}
	for fn in sorted(os.listdir(shard_dir)):
		if not fn.endswith('.tar'):
			continue
		split, scene = fn[:-4].split('_', 1)
		if split == 'test':
			dst = 'test' if scene in TEST7 else 'test_ctx' if scene in CTX else None
		else:
			assert scene not in TEST7 | CTX, fn
			dst = split
		if dst is None:
			continue
		meta, wav = shard_items(os.path.join(shard_dir, fn))
		for m in meta:
			x, sr = sf.read(io.BytesIO(wav[m['stem']]), dtype='int16')
			assert sr == FS and x.shape[1] == 2
			if len(x) < NS:
				excl['short'] = excl.get('short', 0) + 1
				continue
			if dst in ('train', 'val') and not label_ok(scene, m['stem']):
				excl[f'label_{scene}'] = excl.get(f'label_{scene}', 0) + 1
				continue
			s0 = (len(x) - NS) // 2
			lab = m['tdoa_s']
			if scene in CTX:  # far field, el 0, az + 180 (unreliable; context)
				lab = -(0.12 / 343.0) * math.cos(math.radians(m['az'] + 180.0))
			pools[dst].append(dict(stem=m['stem'], scene=scene, speaker=m['speaker'], az=m['az'], el=m['el'], dist=m['dist'],
			                       tdoa_s=float(lab), start=int(s0), x=x[s0:s0 + NS]))
		print(f'[probe] {fn}: pools {[(k, len(v)) for k, v in pools.items()]}', flush=True)
	# train: stratified by scene, proportional, seeded
	tr = pools['train']
	if len(tr) > n_train:
		sc = np.array([u['scene'] for u in tr])
		keep = []
		for s in sorted(set(sc)):
			ix = np.flatnonzero(sc == s)
			k = int(round(n_train * len(ix) / len(tr)))
			keep += rng.choice(ix, min(k, len(ix)), replace=False).tolist()
		pools['train'] = [tr[i] for i in sorted(keep)]
	stats = {'excluded': excl, 'n': {k: len(v) for k, v in pools.items()}, 'seed': seed, 'n_train_cap': n_train,
	         'per_scene': {k: {s: sum(u['scene'] == s for u in v) for s in sorted({u['scene'] for u in v})} for k, v in pools.items()},
	         'label_std_us': {k: float(np.std([u['tdoa_s'] for u in v]) * 1e6) for k, v in pools.items() if v}}
	with tarfile.open(out_tar + '.part', 'w') as tf:
		rows = []
		for split, items in pools.items():
			for i, u in enumerate(items):
				b = io.BytesIO()
				sf.write(b, u['x'], FS, subtype='PCM_16', format='WAV')
				d = b.getvalue()
				ti = tarfile.TarInfo(f'{split}/{i}.wav'); ti.size = len(d)
				tf.addfile(ti, io.BytesIO(d))
				rows.append(dict(split=split, i=i, **{k: v for k, v in u.items() if k != 'x'}))
		js = ('\n'.join(json.dumps(r) for r in rows) + '\n').encode()
		ti = tarfile.TarInfo('meta.jsonl'); ti.size = len(js)
		tf.addfile(ti, io.BytesIO(js))
	os.replace(out_tar + '.part', out_tar)
	open(out_tar + '.meta.jsonl', 'w').write(js.decode())
	json.dump(stats, open(out_tar + '.stats.json', 'w'), indent=1)
	print('[probe]', json.dumps(stats), flush=True)


if __name__ == '__main__':
	main(*sys.argv[1:5])
