""" segSAC Phase 0 headroom controls (Yotam 12-07 12:55; decisions a351176). Context only; gate unchanged.
	Same refs / queries / logistic regression / score construction as phase0.py (35-d per-class 1-NN distance, negated;
	refs leave-one-out). argv: base (c2 | gramt).
	(1) kNN scores from the base's own POOLED embedding, cosine distance: primary raw, secondary centred on the ref mean.
	(2) DTW over the base's own TOKEN sequences (tokens.py), Phase-0 DTW settings (cosine frame distance, symmetric2,
	    band 20 %, / (n + m)): primary raw tokens; secondary per-utterance CMVN (as the MFCC pipeline); C2 also tokens
	    restricted to the columns covering the MFCC VAD span (raw).
	Reported per variant: score-only accuracy, base / base (+) scores / delta (points). Out: exp/segsac/phase0/controls_<base>.json """
import json, os, sys, time, warnings
import numpy as np, torch
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phase0 as P0  # noqa: E402
import dtw_mfcc as dm  # noqa: E402
sys.path.insert(0, os.path.expanduser('~/SAC-SAR-SSL/scripts/cue_atlas'))
from label_relevance import wins  # noqa: E402
from sklearn.linear_model import LogisticRegressionCV  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
base = sys.argv[1]
t00 = time.time()


def log(*a):
	print(f'[{time.time() - t00:6.0f}s]', *a, flush=True)


def lr(A, ya, B, yb):  # = phase0.mode_lr lr() = speech_headroom headroom.py lr()
	sc = StandardScaler().fit(A)
	m = LogisticRegressionCV(Cs=np.logspace(-3, 2, 8), cv=5, max_iter=3000, n_jobs=-1).fit(sc.transform(A), ya)
	return float((m.predict(sc.transform(B)) == yb).mean()) * 100


z = np.load(f'{P0.OUT}/dtw.npz')
yr, yq = z['yr'], z['yq']; K = int(yr.max()) + 1


def scores(DQR, DRR):
	DRl = DRR.copy(); np.fill_diagonal(DRl, np.inf)
	return (-np.stack([DRl[:, yr == k].min(1) for k in range(K)], 1), -np.stack([DQR[:, yr == k].min(1) for k in range(K)], 1))


KNOWN = base in ('c2', 'gramt')  # else a segsac 2A run (12-07 14:16): pooled SC2 readout from tokens.py
Er = np.load(f'{P0.ATLAS}/pemb_{base}_speech_sc2_ref.npy' if KNOWN else f'{P0.OUT}/pemb_{base}_ref.npy').astype(np.float64)
Eq = np.load(f'{P0.OUT}/qemb_{base}.npy' if KNOWN else f'{P0.OUT}/pemb_{base}_query.npy').astype(np.float64)
k = Er.std(0) > 0; Er, Eq = Er[:, k], Eq[:, k]
Ar, Aq = wins(Er, Eq); acc_base = lr(Ar, yr, Aq, yq)
log(f'{base} base {acc_base:.1f}')
res = {'base': base, 'acc_base': acc_base, 'variants': {}}


def report(name, Sr, Sq, extra=None):
	Ar, Aq = wins(Sr, Sq); alone = lr(Ar, yr, Aq, yq)
	Ar, Aq = wins(np.hstack([Er, Sr]), np.hstack([Eq, Sq])); both = lr(Ar, yr, Aq, yq)
	o = np.argmax(Sq, 1); nn1 = float((o == yq).mean() * 100)  # 1-NN accuracy = argmax of the class scores
	res['variants'][name] = {'acc_scores_alone': alone, 'acc_1nn': nn1, 'acc_base_plus': both, 'dacc': both - acc_base, **(extra or {})}
	log(f'{name}: 1-NN {nn1:.1f}, scores alone {alone:.1f}, base {acc_base:.1f} -> {both:.1f} (Δ {both - acc_base:+.1f})')
	json.dump(res, open(f'{P0.OUT}/controls_{base}.json', 'w'), indent=1)


def cosd(A, B):
	A = A / np.linalg.norm(A, axis=1, keepdims=True); B = B / np.linalg.norm(B, axis=1, keepdims=True)
	return 1 - A @ B.T


if not KNOWN:  # context: the Phase-0 MFCC-DTW scores beyond this base
	report('mfcc_dtw', z['scoreR'], z['scoreQ'])
# (1) pooled-embedding kNN
for name, (R, Q) in (('ctrl1_pooled_knn_raw', (Er, Eq)), ('ctrl1_pooled_knn_centred', (Er - Er.mean(0), Eq - Er.mean(0))))[:2 if KNOWN else 1]:
	report(name, *scores(cosd(Q, R), cosd(R, R)))

# (2) token-sequence DTW
def load_tok(part):
	t = np.load(f'{P0.OUT}/tok_{base}_{part}.npz'); X, off = t['X'].astype(np.float32), t['off']
	return [torch.from_numpy(X[off[i]:off[i + 1]]) for i in range(len(off) - 1)]


TR, TQ = load_tok('ref'), load_tok('query')
assert len(TR) == len(yr) and len(TQ) == len(yq)
unit = lambda S: [torch.nn.functional.normalize(s, dim=1) for s in S]
variants = [('ctrl2_tokdtw_raw', unit(TR), unit(TQ)), ('ctrl2_tokdtw_cmvn', [dm.cmvn_unit(s) for s in TR], [dm.cmvn_unit(s) for s in TQ])]
if base == 'c2':  # columns covering the MFCC VAD span (phase0 seq(): frames a..b-1 -> columns a//16 .. (b-1)//16)
	d = json.load(open(f'{P0.OUT}/draw.json'))
	spans = []
	for w, _ in d['refs'] + d['queries']:
		a, b = dm.vad_trim(P0.load_mid(w)); spans.append((a // 16, (b - 1) // 16 + 1))
	cut = lambda S, sp: [s[min(c0, s.shape[0] - 1):max(min(c1, s.shape[0]), min(c0, s.shape[0] - 1) + 1)] for s, (c0, c1) in zip(S, sp)]
	variants.append(('ctrl2_tokdtw_vadcols_raw', unit(cut(TR, spans[:len(TR)])), unit(cut(TQ, spans[len(TR):]))))
L = np.array([s.shape[0] for s in TR]); log(f'token seqs: ref len min/med/max {L.min()}/{np.median(L):.0f}/{L.max()}, dim {TR[0].shape[1]}')
for name, R, Q in variants:
	t0 = time.time()
	DQR = dm.dtw_matrix_block(Q, R).numpy(); DRR = dm.dtw_matrix_block(R, R).numpy()
	assert np.isfinite(DQR).all() and np.isfinite(DRR).all()
	report(name, *scores(DQR, DRR), {'dtw_seconds': time.time() - t0, 'len_med': float(np.median([s.shape[0] for s in R]))})
log('done')
