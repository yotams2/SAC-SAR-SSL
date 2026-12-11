"""RealMAN pilot step 2 (decisions 2026-12-09 08:08 / 15:15): frozen TDOA linear probe, pair 9-13.
Per model: standardise embeddings on train (mean / std), ridge regression of the label TDOA (µs), alpha from the grid
10^[-3..5] chosen by val MAE, refit on train only (val is never trained on), report test MAE on the 7 held-out scenes
(overall = mean over clips; also per scene and the scene-mean), and test_ctx (Car-Gasoline, unreliable labels: context).
Then the pre-registered rules on the 7-scene test MAE (single seed):
  SAC HELPS ON REAL   MAE(sac_rm) <= 0.95 * MAE(nosac_rm)
  REAL DATA HELPS     min(MAE(sac_rm), MAE(sac_sim2rm)) <= 0.95 * MAE(sac_2x)
  REAL-ONLY SUFFICES  MAE(sac_rm) <= 1.05 * MAE(sac_sim2rm)
usage: python probe_tdoa.py PROBE_TAR EMB_DIR OUT_JSON [models...]  (default: every <model>.npz in EMB_DIR, smoke files excluded)
"""
import glob, json, os, sys
import numpy as np

ALPHAS = 10.0 ** np.arange(-3, 6)


def ridge_fit(X, y, a):
	# dual / primal by shape; X standardised, y centred
	n, d = X.shape
	if d <= n:
		w = np.linalg.solve(X.T @ X + a * np.eye(d), X.T @ y)
	else:
		w = X.T @ np.linalg.solve(X @ X.T + a * np.eye(n), y)
	return w


def probe(npz, meta):
	E = np.load(npz)
	lab = {s: np.array([meta[(s, int(i))]['tdoa_s'] for i in E[f'ids_{s}']]) * 1e6 for s in ('train', 'val', 'test', 'test_ctx')}
	scene = {s: np.array([meta[(s, int(i))]['scene'] for i in E[f'ids_{s}']]) for s in ('test', 'test_ctx')}
	Xtr = E['Z_train'].astype(np.float64)
	mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
	f = lambda X: (X.astype(np.float64) - mu) / sd
	ym = lab['train'].mean()
	Xs = f(Xtr)
	val = {}
	for a in ALPHAS:
		w = ridge_fit(Xs, lab['train'] - ym, a)
		val[float(a)] = float(np.mean(np.abs(f(E['Z_val']) @ w + ym - lab['val'])))
	a = min(val, key=val.get)
	w = ridge_fit(Xs, lab['train'] - ym, a)
	res = {'alpha': a, 'val_mae_us': val[a], 'val_curve': val, 'dim': int(Xtr.shape[1]), 'n': {s: int(len(lab[s])) for s in lab}}
	for s in ('test', 'test_ctx'):
		if len(lab[s]) == 0:
			continue
		e = np.abs(f(E[f'Z_{s}']) @ w + ym - lab[s])
		res[f'{s}_mae_us'] = float(e.mean())
		res[f'{s}_mae_samples16k'] = float(e.mean() * FS16)
		res[f'{s}_per_scene_mae_us'] = {c: float(e[scene[s] == c].mean()) for c in sorted(set(scene[s]))}
		res[f'{s}_scene_mean_mae_us'] = float(np.mean(list(res[f'{s}_per_scene_mae_us'].values())))
	res['train_mae_us'] = float(np.mean(np.abs(Xs @ w + ym - lab['train'])))
	res['label_std_us'] = {s: float(lab[s].std()) for s in lab if len(lab[s])}
	res['predict_mean_test_mae_us'] = float(np.mean(np.abs(ym - lab['test'])))
	return res


FS16 = 16000 / 1e6


def main(tar, emb_dir, out, *models):
	meta = {}
	for l in open(tar + '.meta.jsonl'):
		if l.strip():
			m = json.loads(l); meta[(m['split'], m['i'])] = m
	if not models:
		models = sorted(os.path.basename(p)[:-4] for p in glob.glob(f'{emb_dir}/*.npz') if not p.endswith('_smoke.npz'))
	R = {}
	for m in models:
		R[m] = probe(f'{emb_dir}/{m}.npz', meta)
		r = R[m]
		print(f"{m:18s} d {r['dim']:5d} alpha {r['alpha']:8.0e}  val {r['val_mae_us']:6.1f}  TEST(7) {r.get('test_mae_us', float('nan')):6.1f} us "
		      f"(scene-mean {r.get('test_scene_mean_mae_us', float('nan')):6.1f})  ctx Car-Gasoline {r.get('test_ctx_mae_us', float('nan')):6.1f}  train {r['train_mae_us']:6.1f}", flush=True)
	t = {m: R[m].get('test_mae_us') for m in R}
	rules = {}
	# no-SAC arm = the rerun _r2: ipd16_nosac_rm diverged at epoch 16 (decisions 2026-12-11)
	if all(k in t for k in ('ipd16_sac_rm', 'ipd16_nosac_rm_r2')):
		rules['SAC_HELPS_ON_REAL'] = dict(value=t['ipd16_sac_rm'] / t['ipd16_nosac_rm_r2'], pass_=t['ipd16_sac_rm'] <= 0.95 * t['ipd16_nosac_rm_r2'])
	if all(k in t for k in ('ipd16_sac_rm', 'ipd16_sac_sim2rm', 'ipd16_sac_2x')):
		mn = min(t['ipd16_sac_rm'], t['ipd16_sac_sim2rm'])
		rules['REAL_DATA_HELPS'] = dict(value=mn / t['ipd16_sac_2x'], pass_=mn <= 0.95 * t['ipd16_sac_2x'])
		rules['REAL_ONLY_SUFFICES'] = dict(value=t['ipd16_sac_rm'] / t['ipd16_sac_sim2rm'], pass_=t['ipd16_sac_rm'] <= 1.05 * t['ipd16_sac_sim2rm'])
	for k, v in rules.items():
		print(f'[rule] {k}: ratio {v["value"]:.3f} -> {"PASS" if v["pass_"] else "FAIL"}', flush=True)
	if not rules:
		print('[rule] not computable yet (needs ipd16_sac_rm / nosac_rm / sac_sim2rm / sac_2x embeddings)', flush=True)
	json.dump({'models': R, 'rules': rules}, open(out, 'w'), indent=1)


if __name__ == '__main__':
	main(*sys.argv[1:])
