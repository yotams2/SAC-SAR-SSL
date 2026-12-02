""" 2x render post-check (12-02): every clip's (speaker, first utterance, crop) in <tar>.meta.npz equals the coverage
	simulation's draw for its utterance id (size_sweep.py, seed 2e7), so the sweep's numbers are the rendered set's
	exact statistics; then unique hours / crop-h per unique h recomputed from the render's own draws.
	argv: tar src_dir(tc100 subset, local) chosen_tsv """
import csv, os, sys
import numpy as np, soundfile
tar, src, tsv = sys.argv[1], sys.argv[2], sys.argv[3]
SEED, NS = 20_000_000, int(4.112 * 16000)
m = np.load(tar + '.meta.npz', allow_pickle=True)
assert int(m['seed']) == SEED and int(m['k']) == 1, (m['seed'], m['k'])
rows = list(csv.DictReader(open(tsv), delimiter='\t'))
by = {}
for r in rows: by.setdefault(r['spk'], []).append(r['relpath'])
spks = sorted(by); utts = [sorted(by[s]) for s in spks]
dur = [[soundfile.info(os.path.join(src, p)).frames for p in u] for u in utts]
cov = {}; bad = 0
for c in range(len(m['clip'])):
	u = int(m['utt'][c]); rs = np.random.RandomState(SEED + 1_000_000 + u)
	si = rs.randint(len(spks)); ui = rs.randint(len(utts[si]))
	tot, i, parts = 0, ui, []
	while tot < NS: parts.append((i, tot)); tot += dur[si][i]; i = (i + 1) % len(utts[si])
	st = rs.randint(0, tot - NS + 1)
	ok = str(m['spk'][c]) == spks[si] and os.path.basename(str(m['utt_path'][c])) == os.path.basename(utts[si][ui]) and int(m['crop'][c]) == st
	bad += not ok
	for (i, off) in parts:
		a, b = max(st, off), min(st + NS, off + dur[si][i])
		if b > a: cov.setdefault((si, i), []).append((a - off, b - off))
uniq = 0
for iv in cov.values():
	iv.sort(); cs, ce = iv[0]
	for a, b in iv[1:]:
		if a > ce: uniq += ce - cs; cs, ce = a, b
		else: ce = max(ce, b)
	uniq += ce - cs
n = len(m['clip'])
print(f'[render check] {n} clips; draw mismatches vs simulation: {bad}; unique hours {uniq / 57.6e6:.3f}; '
	  f'crop-h per unique h {n * NS / uniq:.3f}; utterances in source {sum(map(len, utts))}, touched {len(cov)}; '
	  f'unique utterance ids {len(set(m["utt"].tolist()))}; scenes {len(set(m["scene"].tolist()))}')
assert bad == 0
