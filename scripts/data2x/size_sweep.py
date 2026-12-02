""" 2x source size (Yotam 12-02 23:09): speaker-balanced sub-subsets of the staged 49.6-h LibriSpeech subset, sized so
	50,000 1x-style crops reproduce 1x: unique hours 23.4 +- 1 AND crop-hours per unique hour 2.44 +- 0.1.
	Per speaker k (sorted names): RandomState(20,000,000 + k).permutation of its sorted staged utterances, taken in that
	order while the speaker total <= H*3600/251 (crossing utterance taken if nearer); nested in the staged set.
	Coverage drawn exactly as gen_simu_paired.Renderer.utterance with --seed 20,000,000 and the renderer's speaker /
	utterance order (sorted names / paths), so for the chosen size these are the EXACT statistics of the render.
	argv: ls_tc100_extracted_dir staged_tsv out_prefix """
import csv, json, os, sys
import numpy as np, soundfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
SEED, N, NS = 20_000_000, 50_000, int(4.112 * 16000)
ls, tsv, out = sys.argv[1], sys.argv[2], sys.argv[3]

def coverage(spk_durs, seed=SEED):
	cov = [[[] for _ in d] for d in spk_durs]; hits = [np.zeros(len(d), int) for d in spk_durs]
	for u in range(N):
		rs = np.random.RandomState(seed + 1_000_000 + u)
		si = rs.randint(len(spk_durs)); d = spk_durs[si]; ui = rs.randint(len(d))
		tot, i, parts = 0, ui, []
		while tot < NS:
			parts.append((i, tot)); tot += d[i]; i = (i + 1) % len(d)
		st = rs.randint(0, tot - NS + 1); en = st + NS
		for (i, off) in parts:
			a, b = max(st, off), min(en, off + d[i])
			if b > a: cov[si][i].append((a - off, b - off)); hits[si][i] += 1
	uniq = 0
	for s in cov:
		for iv in s:
			if iv:
				iv.sort(); cs, ce = iv[0]
				for a, b in iv[1:]:
					if a > ce: uniq += ce - cs; cs, ce = a, b
					else: ce = max(ce, b)
				uniq += ce - cs
	h = np.concatenate(hits); used = h[h > 0]; total = sum(d.sum() for d in spk_durs)
	return {'source_hours': total / 57.6e6, 'utterances': int(len(h)), 'unique_hours_covered': uniq / 57.6e6,
			'frac_source_covered': uniq / total, 'utts_touched': int((h > 0).sum()), 'crops_per_touched_utt_mean': float(used.mean()),
			'p50': float(np.median(used)), 'p90': float(np.percentile(used, 90)), 'max': int(used.max()),
			'crop_hours': N * NS / 57.6e6, 'crop_hours_per_unique_hour': N * NS / uniq}

rows = list(csv.DictReader(open(tsv), delimiter='\t'))
by = {}
for r in rows: by.setdefault(r['spk'], []).append(r)
spks = sorted(by)
# per speaker k (index in sorted speaker names): a seeded order of its staged utterances, RandomState(SEED + k)
order = {}
for k, s in enumerate(spks):
	paths = sorted(r['relpath'] for r in by[s])
	order[s] = [paths[i] for i in np.random.RandomState(SEED + k).permutation(len(paths))]
dur = {r['relpath']: soundfile.info(os.path.join(ls, r['relpath'])).frames for r in rows}

def subset(H):
	q = H * 3600 * 16000 / len(spks); sel = {}
	for s in spks:
		tot, take = 0, []
		for p in order[s]:
			if tot + dur[p] <= q or abs(tot + dur[p] - q) < abs(tot - q): take.append(p); tot += dur[p]
			if tot >= q: break
		sel[s] = sorted(take)  # renderer order = sorted paths
	return sel

res, ok = {}, []
for H in [26, 28, 30, 31, 32, 33, 34, 35, 36, 38, 40]:
	sel = subset(H)
	c = coverage([np.array([dur[p] for p in sel[s]]) for s in spks])
	c['pass'] = bool(abs(c['unique_hours_covered'] - 23.4) <= 1 and abs(c['crop_hours_per_unique_hour'] - 2.44) <= 0.1)
	res[H] = c; print(H, json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in c.items()}), flush=True)
	if c['pass']: ok.append(H)
best = min(res, key=lambda H: abs(res[H]['unique_hours_covered'] - 23.4) / 1 + abs(res[H]['crop_hours_per_unique_hour'] - 2.44) / 0.1)
sel = subset(best)
with open(out + '.tsv', 'w') as f:
	f.write('spk\trelpath\tsec\n')
	for s in spks:
		for p in sel[s]: f.write(f'{s}\t{p}\t{dur[p] / 16000:.4f}\n')
json.dump({'chosen_hours_target': best, 'passing': ok, 'chosen': res[best], 'sweep': res, 'selection_seed': SEED, 'render_seed': SEED,
		   'rule': 'unique 23.4 +- 1 and crop-h/unique-h 2.44 +- 0.1 (Yotam 23:09)', 'nested_in': tsv}, open(out + '.json', 'w'), indent=1)
print('PASSING', ok, 'CHOSEN', best, json.dumps(res[best], indent=1))
