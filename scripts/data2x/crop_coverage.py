""" 2x data track (12-02): unique hours + crops-per-source of 50,000 4.112-s crops drawn the 1x way (gen_simu_paired
	Renderer.utterance = WSJ0Dataset: uniform speaker, uniform utterance, pad with the speaker's next utterances, uniform
	crop), seed 2e7 (1x's own draws are not recorded: this is the expected coverage, same procedure for every source).
	argv: wsj0_tr_dir ls_subset_tsv ls_tc100_dir n_clips """
import json, os, sys
import numpy as np, soundfile
sys.path.insert(0, os.path.expanduser('~/SAC-SAR-SSL/code/data_generation'))
from utils_src import explore_corpus
wsj, tsv, lsdir, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
NS = int(4.112 * 16000)

def leaves(t):
	return [p for v in t.values() for p in (leaves(v) if isinstance(v, dict) else [v])]

def coverage(spk_durs, seed):
	""" spk_durs: list (speaker) of arrays of utterance lengths (samples), in the renderer's order """
	cov = [[[] for _ in d] for d in spk_durs]  # covered intervals per utterance
	hits = [np.zeros(len(d), int) for d in spk_durs]
	for u in range(n):
		rs = np.random.RandomState(seed + 1_000_000 + u)
		si = rs.randint(len(spk_durs)); d = spk_durs[si]; ui = rs.randint(len(d))
		tot, i, parts = 0, ui, []
		while tot < NS:
			parts.append((i, tot)); tot += d[i]; i = (i + 1) % len(d)
		st = rs.randint(0, tot - NS + 1); en = st + NS
		for (i, off) in parts:
			a, b = max(st, off), min(en, off + d[i])
			if b > a:
				cov[si][i].append((a - off, b - off)); hits[si][i] += 1
	uniq = 0
	for s in cov:
		for iv in s:
			if iv:
				iv.sort(); cs, ce = iv[0]
				for a, b in iv[1:]:
					if a > ce: uniq += ce - cs; cs, ce = a, b
					else: ce = max(ce, b)
				uniq += ce - cs
	h = np.concatenate(hits); total = sum(d.sum() for d in spk_durs)
	used = h[h > 0]
	return {'source_hours': total / 16000 / 3600, 'utterances': int(len(h)), 'unique_hours_covered': uniq / 16000 / 3600,
			'frac_source_covered': uniq / total, 'utts_touched': int((h > 0).sum()),
			'crops_per_touched_utt_mean': float(used.mean()), 'p50': float(np.median(used)), 'p90': float(np.percentile(used, 90)),
			'max': int(used.max()), 'crop_hours': n * NS / 16000 / 3600, 'crop_hours_per_unique_hour': n * NS / uniq}

cw, _ = explore_corpus(wsj, 'wav')
W = [np.array([soundfile.info(p).frames for p in sorted(leaves(cw[s]))]) for s in sorted(cw)]
res = {'n_clips': n, 'wsj0_tr (1x source)': coverage(W, 20_000_000)}
import csv
rows = list(csv.DictReader(open(tsv), delimiter='\t'))
by = {}
for r in rows: by.setdefault(r['spk'], []).append(r)
L = [np.array([soundfile.info(os.path.join(lsdir, r['relpath'])).frames for r in sorted(by[s], key=lambda r: r['relpath'])]) for s in sorted(by)]
res['librispeech subset = WSJ0 hours (staged)'] = coverage(L, 20_000_000)
# 14-h speaker-balanced subset: the first utterances of each staged speaker's (seeded) selection up to 14 h / 251
q = 14 * 3600 * 16000 / len(L)
L14 = []
for d in L:
	c = np.cumsum(d); k = max(1, int(np.searchsorted(c, q)) + 1); L14.append(d[:k])
res['librispeech 14 h subset'] = coverage(L14, 20_000_000)
print(json.dumps(res, indent=1))
json.dump(res, open('/scratch200/yotams2/SAC-SAR-SSL/data/crop_coverage.json', 'w'), indent=1)
