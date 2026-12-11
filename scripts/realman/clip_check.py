"""Clipped-pair dry-run check + clip level (decisions 12-12 pre-registration). argv: <ssamba_pretrain dir> <_dry_rm_clip dir> <out json>.
PASS needs, per arm: args diff vs the original run = only clip_grad_norm / log_grad_norm / loss_guard / snapshot_epochs (+ local keys,
trainer keys newer than the original at their defaults); 390 steps / epoch; finite losses and grad norms; input (+ cue) stats equal
to the original's; 500 grad-norm rows. Forced-clipping test: every step clipped, finite. C = 2 x max(p95 over steps 100..499)."""
import json, math, sys
import numpy as np
E, O, OUT = sys.argv[1:4]
load = lambda d: json.load(open(f'{d}/args.json'))
local = {'exp_dir', 'max_steps', 'num_val', 'num_workers'}
NEWDEF = {'grad_share_every': 0, 'train_subset': None, 'loss_guard': 0.0, 'clip_grad_norm': 0.0, 'log_grad_norm': False}
ALLOWED = {'clip_grad_norm': 0.0, 'log_grad_norm': True, 'loss_guard': 3.0, 'snapshot_epochs': [10]}
ok, res = True, {}
for arm in ('nosac_rm', 'sac_rm'):
	P, N = load(f'{E}/ipd16_{arm}'), load(f'{O}/{arm}_clip')
	d = {k: (P.get(k, '<absent>'), N.get(k, '<absent>')) for k in set(P) | set(N) if k not in local and P.get(k, '<absent>') != N.get(k, '<absent>')}
	bad = {k: v for k, v in d.items() if not (k in ALLOWED and N.get(k) == ALLOWED[k]) and not (k not in P and k in NEWDEF and N.get(k) == NEWDEF[k])}
	print(f'[diff] {arm}_clip vs ipd16_{arm}: {d}; NOT allowed: {bad or "none"}'); ok &= not bad
	L = [json.loads(l) for l in open(f'{O}/{arm}_clip/log.jsonl')]; tr = [r for r in L if 's_per_step' in r]
	spe = round(tr[-1]['step'] / tr[-1]['epoch']); fin = all(math.isfinite(v) for r in L for k, v in r.items() if isinstance(v, float))
	G = {}
	for l in open(f'{O}/{arm}_clip/grad_norm.jsonl'):
		g = json.loads(l); G[g['step']] = g
	gn = np.array([G[s]['gn'] for s in sorted(G) if s >= 100]); ge = np.array([G[s]['gn_enc'] for s in sorted(G) if s >= 100])
	fin &= bool(np.isfinite(gn).all()) and len(G) == 500 and not any(g['clipped'] for g in G.values())
	sp, sn = (json.load(open(f'{q}/norm_stats.json')) for q in (f'{E}/ipd16_{arm}', f'{O}/{arm}_clip'))
	same = np.allclose(sp['input_mean'], sn['input_mean']) and np.allclose(sp['input_std'], sn['input_std'])
	if arm == 'sac_rm':
		same &= all(np.isclose(sp['sac_feature_stats'][k]['mean'], sn['sac_feature_stats'][k]['mean']) and np.isclose(sp['sac_feature_stats'][k]['std'], sn['sac_feature_stats'][k]['std']) for k in sp['sac_feature_stats'])
	print(f'[steps] {arm}_clip: last step {tr[-1]["step"]}, steps/epoch {spe} (390), finite {fin}, grad-norm rows {len(G)}, stats = original {same}, s/step {tr[-1]["s_per_step"]:.2f}')
	ok &= spe == 390 and fin and same
	res[arm] = dict(p50=float(np.percentile(gn, 50)), p95=float(np.percentile(gn, 95)), p99=float(np.percentile(gn, 99)), max=float(gn.max()),
	                enc_p95=float(np.percentile(ge, 95)), first100_max=float(max(G[s]['gn'] for s in G if s < 100)), s_per_step=tr[-1]['s_per_step'])
	print(f'[gradnorm] {arm}: steps 100-499 total-norm p50 {res[arm]["p50"]:.4g} p95 {res[arm]["p95"]:.4g} p99 {res[arm]["p99"]:.4g} max {res[arm]["max"]:.4g}; encoder p95 {res[arm]["enc_p95"]:.4g}')
T = [json.loads(l) for l in open(f'{O}/cliptest/grad_norm.jsonl')]
tl = [json.loads(l) for l in open(f'{O}/cliptest/log.jsonl')]
ct = len(T) == 30 and all(t['clipped'] for t in T) and all(math.isfinite(v) for r in tl for v in r.values() if isinstance(v, float)) and len([r for r in tl if 'clip_frac' in r]) > 0 and all(abs(r['clip_frac'] - 1) < 1e-9 for r in tl if 'clip_frac' in r)  # training rows only (the last row is a val row)
print(f'[cliptest] 30 steps at C=1e-3: rows {len(T)}, all clipped {all(t["clipped"] for t in T)}, logged clip_frac {[r["clip_frac"] for r in tl if "clip_frac" in r]} -> {"OK" if ct else "FAIL"}'); ok &= ct
C = 2 * max(res['nosac_rm']['p95'], res['sac_rm']['p95'])
for arm in res:
	G = [json.loads(l) for l in open(f'{O}/{arm}_clip/grad_norm.jsonl')]
	res[arm]['would_clip_frac_steps100plus'] = float(np.mean([g['gn'] > C for g in G if g['step'] >= 100]))
print(f'[clip] C = 2 x max(p95) = {C:.6g}; dry-run steps 100-499 above C: nosac {res["nosac_rm"]["would_clip_frac_steps100plus"]:.2%}, sac {res["sac_rm"]["would_clip_frac_steps100plus"]:.2%}')
json.dump(dict(clip=C, pass_=bool(ok), arms=res), open(OUT, 'w'), indent=1)
print('[dry run] ' + ('PASS' if ok else 'FAIL'))
