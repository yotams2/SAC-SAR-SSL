""" 2x data track (Yotam 12-02 21:25, A1): speaker-balanced subset of LibriSpeech train-clean-100 whose UNIQUE hours
	match WSJ0 tr (the 1x source), for gen_simu_paired.py --src_ext flac. argv: wsj0_tr_dir ls_tc100_dir out_prefix seed
	1. WSJ0 tr: n speakers / utterances / hours; check the renderer's new per-speaker list (_leaves, sorted) == the old
	   one (sorted(corpus[spk].values())), so 1x-style renders are unchanged.
	2. LibriSpeech: durations of every flac; per speaker, a seeded shuffle of its sorted utterances, taken in order while
	   the speaker's total stays <= quota (= WSJ0 hours / n LS speakers; the crossing utterance is taken if that lands
	   nearer the quota). Writes <out>.tsv (spk, chapter, utt, path relative to tc100, sec) and <out>.json (stats). """
import json, os, sys
import numpy as np, soundfile
sys.path.insert(0, os.path.expanduser('~/SAC-SAR-SSL/code/data_generation'))
from utils_src import explore_corpus
wsj, ls, out, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])

def leaves(t):
	return [p for v in t.values() for p in (leaves(v) if isinstance(v, dict) else [v])]

cw, _ = explore_corpus(wsj, 'wav')
same = all(sorted(leaves(cw[s])) == sorted(cw[s].values()) for s in cw)
wd = {s: [soundfile.info(p).duration for p in cw[s].values()] for s in cw}
w_sec = sum(map(sum, wd.values())); w_n = sum(map(len, wd.values()))
print(f'[wsj0 tr] {len(cw)} speakers, {w_n} utterances, {w_sec / 3600:.3f} h; renderer list unchanged: {same}')
assert same

cl, _ = explore_corpus(ls, 'flac')
spks = sorted(cl)
quota = w_sec / len(spks)
rows, per_spk, all_sec, all_n = [], {}, 0.0, 0
for k, s in enumerate(spks):
	paths = sorted(leaves(cl[s]))
	durs = [soundfile.info(p).duration for p in paths]
	all_sec += sum(durs); all_n += len(paths)
	order = np.random.RandomState(seed + k).permutation(len(paths))
	tot, take = 0.0, []
	for i in order:
		if tot + durs[i] <= quota or abs(tot + durs[i] - quota) < abs(tot - quota):
			take.append(i); tot += durs[i]
		if tot >= quota:
			break
	per_spk[s] = tot
	for i in sorted(take):
		rel = os.path.relpath(paths[i], ls)
		rows.append((s, rel.split('/')[1], os.path.basename(paths[i])[:-5], rel, durs[i]))
	assert all(soundfile.info(paths[i]).samplerate == 16000 for i in take[:3])
sec = sum(r[4] for r in rows); v = np.array(list(per_spk.values()))
with open(out + '.tsv', 'w') as f:
	f.write('spk\tchapter\tutt\trelpath\tsec\n')
	for r in rows:
		f.write('\t'.join(map(str, r[:4])) + f'\t{r[4]:.4f}\n')
st = {'seed': seed, 'wsj0_tr': {'speakers': len(cw), 'utterances': w_n, 'hours': w_sec / 3600},
	  'librispeech_tc100_full': {'speakers': len(spks), 'utterances': all_n, 'hours': all_sec / 3600},
	  'subset': {'speakers': len(per_spk), 'utterances': len(rows), 'hours': sec / 3600, 'quota_sec': quota,
				 'per_spk_sec_min': float(v.min()), 'per_spk_sec_median': float(np.median(v)), 'per_spk_sec_max': float(v.max()),
				 'utt_sec_mean': float(np.mean([r[4] for r in rows]))}}
json.dump(st, open(out + '.json', 'w'), indent=1)
print(json.dumps(st, indent=1))
