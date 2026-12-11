"""RealMAN pilot Step 1 dry-run checks (decisions 2026-12-09 08:08). argv: <ssamba_pretrain exp dir> <dry-run out dir> <tar>.
Config diff of each arm vs ipd16_sac_2x: allowed = tar, extra_tar, nepoch, lr_patience (the 1x recipe; steps matched),
sac_lambda (nosac_rm only: 0), init_encoder (sac_sim2rm only). Also: train / val sizes, steps per epoch (expected 390 ->
30 ep = 11,700; sac_2x = 781 x 15 = 11,715), which input / cue stats each arm uses, and that losses are finite.
Prints [dry run] PASS / FAIL."""
import json, math, sys
import numpy as np
E, O, TAR = sys.argv[1:4]
load = lambda d: json.load(open(f'{d}/args.json'))
R = load(f'{E}/ipd16_sac_2x')
local = {'exp_dir', 'max_steps', 'num_val', 'num_workers'}
SAC2X = f'{E}/ipd16_sac_2x/encoder_final.pth'
ARMS = {'nosac_rm': {'tar': TAR, 'extra_tar': [], 'nepoch': 30, 'lr_patience': 2, 'sac_lambda': 0.0},
        'sac_rm': {'tar': TAR, 'extra_tar': [], 'nepoch': 30, 'lr_patience': 2},
        'sac_sim2rm': {'tar': TAR, 'extra_tar': [], 'nepoch': 30, 'lr_patience': 2, 'init_encoder': SAC2X}}
ARMS['nosac_rm_r2'] = {**ARMS['nosac_rm'], 'loss_guard': 3.0}  # rerun 12-11
if len(sys.argv) > 4:  # only these arms
	ARMS = {a: ARMS[a] for a in sys.argv[4].split(',')}
else:
	del ARMS['nosac_rm_r2']
ok = True
st2x = json.load(open(f'{E}/ipd16_sac_2x/norm_stats.json'))
for arm, want in ARMS.items():
	N = load(f'{O}/{arm}')
	d = {k: (R.get(k, '<absent>'), N.get(k, '<absent>')) for k in set(R) | set(N) if k not in local and N.get(k, '<absent>') != R.get(k, '<absent>')}
	NEW_AT_DEFAULT = {'grad_share_every': 0, 'train_subset': None, 'loss_guard': 0.0}  # trainer keys newer than sac_2x, at their defaults = off (12-09; train_subset 12-10)
	newdef = {k: v for k, v in d.items() if k in NEW_AT_DEFAULT and k not in R and N.get(k) == NEW_AT_DEFAULT[k]}
	d = {k: v for k, v in d.items() if k not in newdef}
	print(f'[diff] {arm}: new trainer keys at default (allowed): {newdef or "none"}')
	bad = {k: v for k, v in d.items() if k not in want or N.get(k) != want[k]}
	miss = {k: v for k, v in want.items() if N.get(k) != v}
	print(f'[diff] {arm} vs ipd16_sac_2x: {json.dumps({k: v for k, v in d.items() if k not in bad})}; NOT allowed {bad or "none"}; missing {miss or "none"}')
	ok &= not bad and not miss
	if arm == 'nosac_rm_r2':  # rerun: identical to the original nosac_rm except the guard
		P = load(f'{E}/ipd16_nosac_rm')
		d1 = {k: (P.get(k, '<absent>'), N.get(k, '<absent>')) for k in set(P) | set(N) if k not in local and P.get(k, '<absent>') != N.get(k, '<absent>')}
		print(f'[diff] {arm} vs ipd16_nosac_rm: {d1}')
		ok &= set(d1) == {'loss_guard'}
		sp, sn = (json.load(open(f'{q}/norm_stats.json')) for q in (f'{E}/ipd16_nosac_rm', f'{O}/{arm}'))
		same = np.allclose(sp['input_mean'], sn['input_mean']) and np.allclose(sp['input_std'], sn['input_std'])
		print(f'[stats] {arm}: input stats = original nosac_rm {same}'); ok &= same
	L = [json.loads(l) for l in open(f'{O}/{arm}/log.jsonl')]
	tr = [r for r in L if 's_per_step' in r]
	ep, st = tr[-1]['epoch'], tr[-1]['step']
	spe = round(st / ep) if ep else None
	fin = all(math.isfinite(v) for r in tr for k, v in r.items() if isinstance(v, float))
	print(f'[steps] {arm}: last logged step {st}, epoch {ep:.3f} -> steps/epoch {spe} (expected 390); 30 ep = {30 * spe if spe else None} '
		  f'(sac_2x 11,715); losses finite {fin}; s/step {tr[-1]["s_per_step"]:.3f}')
	print(f'[loss] {arm}: ' + json.dumps({k: round(v, 4) for k, v in tr[-1].items() if isinstance(v, float)}))
	ok &= spe == 390 and fin
	ns = json.load(open(f'{O}/{arm}/norm_stats.json'))
	same_in = np.allclose(ns['input_mean'], st2x['input_mean']) and np.allclose(ns['input_std'], st2x['input_std'])
	print(f'[stats] {arm}: input stats = sac_2x\'s {same_in} (expected {arm == "sac_sim2rm"}); '
		  f'mean {np.round(ns["input_mean"], 3).tolist()} std {np.round(ns["input_std"], 3).tolist()}')
	ok &= same_in == (arm == 'sac_sim2rm')
	if not arm.startswith('nosac_rm'):
		for k in ('coherence_low', 'coherence_mid', 'coherence_high', 'gcc_phat_max', 'tdoa'):
			a, b = st2x['sac_feature_stats'].get(k), ns['sac_feature_stats'].get(k)
			print(f'[stats]   cue {k:15s}: sim (sac_2x) mean {a["mean"]:.6f} std {a["std"]:.6f} -> RealMAN mean {b["mean"]:.6f} std {b["std"]:.6f}')
		ok &= bool(ns['sac_feature_stats'])
RS = json.load(open(TAR + '.stats.json'))
TEST = {'BadmintonCourt2', 'BasketballCourt1', 'Car-Gasoline', 'Classroom3', 'Library', 'LivingRoom5', 'OfficeRoom2', 'UndergroundParking2'}
for sp in ('pretrain', 'preval'):
	sc, nz = RS[sp + '_scenes'], RS[sp + '_noise_used']
	print(f'[data] {sp}: speech scenes ({len(sc)}) {json.dumps(sc)}')
	print(f'[data] {sp}: NOISE scenes ({len(nz)}) {json.dumps(nz)}')
	ok &= not (set(sc) | set(nz)) & TEST
print(f'[data] noise scenes loaded {RS["noise_scenes"]}; none held out: {not set(RS["noise_scenes"]) & TEST}; '
	  f'speech h kept pretrain {RS["pretrain_h_kept"]:.2f} / {RS["pretrain_h_all"]:.2f}, preval {RS["preval_h_kept"]:.2f} / {RS["preval_h_all"]:.2f}')
ok &= not set(RS['noise_scenes']) & TEST and len(RS['noise_scenes']) == 9
print(f'[stats] sac_2x input mean {np.round(st2x["input_mean"], 3).tolist()} std {np.round(st2x["input_std"], 3).tolist()}')
# SAC gradient share (Yotam 12-09 ~17:15): mean over the logged steps of the gs runs (encoder gradient, |g_term| / |g_total|)
import glob, os
for gsd in sorted(glob.glob(f'{O}/gs_*')):
	G = [json.loads(l) for l in open(f'{gsd}/log.jsonl') if '"gs_total_norm"' in l]
	if not G:
		print(f'[gradshare] {os.path.basename(gsd)}: NO grad-share rows (WARNING, not a config failure)'); continue
	keys = [k for k in G[0] if k.startswith('gs_') and k != 'gs_total_norm']
	m = {k: round(float(np.mean([g[k] for g in G])), 4) for k in keys}
	print(f'[gradshare] {os.path.basename(gsd)} ({len(G)} measurements, steps {G[0]["step"]}..{G[-1]["step"]}): ' + json.dumps(m))
	print(f'[gradshare] {os.path.basename(gsd)} SAC share per step: ' + json.dumps([(g['step'], round(g['gs_sac'], 4)) for g in G]))
print('[dry run] ' + ('PASS' if ok else 'FAIL'))
