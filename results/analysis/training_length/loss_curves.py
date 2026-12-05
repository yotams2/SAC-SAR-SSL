"""§2 of the training-length analysis (Yotam 12-05): per-epoch val loss per term, LR events, last-5 / last-10
relative improvement, power-law vs exponential fits in steps with extrapolation to 2x / 5x / 10x the steps.

Reads only existing log.jsonl files (no training). Run with the sac venv (numpy / scipy / matplotlib), CPU only:
  /scratch200/yotams2/venvs/sac/bin/python loss_curves.py
Writes loss_curves.json, loss_curves.md, fig_val_loss.png next to this file.
"""
import json, os, warnings
import numpy as np
from scipy.optimize import curve_fit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

EXP = '/scratch200/yotams2/SAC-SAR-SSL/exp'
OUT = os.path.dirname(os.path.abspath(__file__))
# (run, dir, schedule). 30-ep runs first, then the 2x runs (§2 scope).
RUNS = [
	('ipd16_nosac', 'ssamba_pretrain/ipd16_nosac', 'plateau'),
	('ipd16_sac', 'ssamba_pretrain/ipd16_sac', 'plateau'),
	('ipd16_sacshuf', 'ssamba_pretrain/ipd16_sacshuf', 'plateau'),
	('ipd3_nosac', 'ssamba_pretrain/ipd3_nosac', 'plateau'),
	('ipd3_sac', 'ssamba_pretrain/ipd3_sac', 'plateau'),
	('pilotC30_v2r', 'joint_pretrain/pilotC30_v2r', 'plateau'),
	('v1bA30noanc_s1', 'joint_pretrain/pilotc_v1bA30noanc_l01_s1', 'plateau'),
	('v1bA30noanc_s2', 'joint_pretrain/pilotc_v1bA30noanc_l01_s2', 'plateau'),
	('ipd16_nosac_2x', 'ssamba_pretrain/ipd16_nosac_2x', 'plateau'),
	('ipd16_sac_2x', 'ssamba_pretrain/ipd16_sac_2x', 'plateau'),
	('specobj_c2_2x', 'joint_pretrain/specobj_c2_2x', 'cosine'),
	('specobj_c4_2x', 'joint_pretrain/specobj_c4_2x', 'cosine'),
]
SKIP_TERMS = ('acc', 'eff_nb', 'emb_std', 'Uniformity', 'Alignment', 'EffectiveRank', 'shufspec', 'shufspat', 'cka', 'r2')


def read_log(path):
	tr, va = {}, {}
	for line in open(path):
		try:
			r = json.loads(line)
		except json.JSONDecodeError:
			continue
		if 'val' in r:
			va[r['step']] = r  # resumed pieces re-log steps: keep the last record per step
		elif 'lr' in r:
			tr[r['step']] = r
	return [tr[k] for k in sorted(tr)], [va[k] for k in sorted(va)]


def lr_events(tr):
	ev, prev = [], None
	for r in tr:
		if prev is not None and r['lr'] < prev * 0.99:
			ev.append({'step': r['step'], 'epoch': round(r['epoch'], 2), 'lr': r['lr']})
		prev = r['lr']
	return ev


def pw(s, a, b, c):  # L_inf + b * s^-c
	return a + b * np.power(s, -c)


def ex(s, a, b, t):  # L_inf + b * exp(-s / t)
	return a + b * np.exp(-s / t)


def fit(fn, s, y, p0):
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		p, cov = curve_fit(fn, s, y, p0=p0, maxfev=200000)
	return p, cov


def extrap(fn, p, cov, s_new, rng, n=2000):
	"""Point + 95 % band from parameter draws N(p, cov) (delta-method-like; dropped draws that give non-finite values)."""
	pt = fn(s_new, *p)
	if not np.all(np.isfinite(cov)):
		return pt, np.full_like(pt, np.nan), np.full_like(pt, np.nan)
	try:
		draws = rng.multivariate_normal(p, cov, size=n)
	except Exception:
		return pt, np.full_like(pt, np.nan), np.full_like(pt, np.nan)
	with np.errstate(all='ignore'):
		v = np.array([fn(s_new, *d) for d in draws])
	v = v[np.all(np.isfinite(v), axis=1)]
	return pt, np.percentile(v, 2.5, axis=0), np.percentile(v, 97.5, axis=0)


def fit_both(s, y, rng):
	res = {}
	y0, yl = y[0], y[-1]
	specs = {'power': (pw, [yl - 0.05 * abs(yl), (y0 - yl) * s[0] ** 0.5, 0.5]),
			 'exp': (ex, [yl - 0.01 * abs(yl), (y0 - yl) * 1.5, s[-1] / 3])}
	n_tr = int(round(len(s) * 2 / 3))
	for name, (fn, p0) in specs.items():
		try:
			p, cov = fit(fn, s, y, p0)
			rmse = float(np.sqrt(np.mean((fn(s, *p) - y) ** 2)))
			k = 3
			aic = float(len(s) * np.log(max(rmse ** 2, 1e-30)) + 2 * k)
			mult = np.array([2.0, 5.0, 10.0])
			pt, lo, hi = extrap(fn, p, cov, s[-1] * mult, rng)
			# honest check: fit on the first 2/3 of the epochs, predict the rest
			try:
				ph, _ = fit(fn, s[:n_tr], y[:n_tr], p0)
				ho = float(np.sqrt(np.mean((fn(s[n_tr:], *ph) - y[n_tr:]) ** 2)))
			except Exception:
				ho = float('nan')
			res[name] = {'params': [float(x) for x in p], 'L_inf': float(p[0]), 'rmse': rmse, 'aic': aic,
						 'holdout_rmse': ho,
						 'extrap': {f'{int(m)}x': {'point': float(a), 'lo95': float(b), 'hi95': float(c)}
									for m, a, b, c in zip(mult, pt, lo, hi)}}
		except Exception as e:
			res[name] = {'error': str(e)[:120]}
	ok = [k for k in res if 'aic' in res[k]]
	res['better_aic'] = min(ok, key=lambda k: res[k]['aic']) if ok else None
	okh = [k for k in ok if np.isfinite(res[k]['holdout_rmse'])]
	res['better_holdout'] = min(okh, key=lambda k: res[k]['holdout_rmse']) if okh else None
	return res


def rel_impr(v, k):
	"""relative improvement (positive = lower loss) of the last epoch vs k epochs before it."""
	if len(v) <= k:
		return None
	return float((v[-1 - k] - v[-1]) / abs(v[-1 - k]))


def main():
	rng = np.random.default_rng(0)
	out = {}
	fig, axes = plt.subplots(3, 4, figsize=(18, 12))
	for ax, (name, d, sched) in zip(axes.ravel(), RUNS):
		args = json.load(open(os.path.join(EXP, d, 'args.json')))
		tr, va = read_log(os.path.join(EXP, d, 'log.jsonl'))
		steps = np.array([r['step'] for r in va], float)
		ep = [round(r['epoch'], 2) for r in va]
		terms = [k for k in va[-1]['val'] if not any(t in k for t in SKIP_TERMS)]
		series = {k: [r['val'].get(k, np.nan) for r in va] for k in terms}
		# train loss at each epoch end (mean of the logged windows inside that epoch)
		tr_ep = {}
		for r in tr:
			e = int(np.ceil(r['epoch'] - 1e-9))
			tr_ep.setdefault(e, []).append(r.get('loss', np.nan))
		train_loss = [float(np.nanmean(tr_ep.get(int(round(e)), [np.nan]))) for e in ep]
		sched = args.get('lr_schedule', sched)  # spatial ssamba trainer: ReduceLROnPlateau only (no lr_schedule arg)
		ev = lr_events(tr) if sched != 'cosine' else []
		lr_peak = max(r['lr'] for r in tr)
		y = np.array(series['loss'], float)
		row = {'dir': d, 'schedule': sched, 'lr_peak': lr_peak, 'nepoch': args.get('nepoch'), 'bs': args.get('bs'),
			   'lr_patience': args.get('lr_patience'), 'epochs_logged': len(va), 'steps': int(steps[-1]),
			   'steps_per_epoch': int(round(steps[-1] / ep[-1])),
			   'val': {k: [float(x) for x in v] for k, v in series.items()}, 'train_loss': train_loss, 'epoch': ep,
			   'lr_reductions': ev, 'n_lr_reductions': len(ev), 'lr_final': tr[-1]['lr'],
			   'early_stopping': 'none (trainer has no early stop; runs to nepoch)',
			   'best_epoch': ep[int(np.argmin(y))],
			   'rel_impr_last5': {k: rel_impr(np.array(v, float), 5) for k, v in series.items()},
			   'rel_impr_last10': {k: rel_impr(np.array(v, float), 10) for k, v in series.items()},
			   'fits_total_val_loss': fit_both(steps, y, rng) if len(y) >= 5 else None}
		out[name] = row
		ax.plot(steps, y, 'o-', ms=3, label='val loss')
		ax.plot(steps, train_loss, 's--', ms=2, alpha=.6, label='train loss (epoch mean)')
		for e in ev:
			ax.axvline(e['step'], color='grey', lw=.6, ls=':')
		f = row['fits_total_val_loss']
		if f:
			sx = np.linspace(steps[0], steps[-1] * 10, 300)
			for nm, fn, c in (('power', pw, 'C2'), ('exp', ex, 'C3')):
				if 'params' in f[nm]:
					ax.plot(sx, fn(sx, *f[nm]['params']), color=c, lw=1, label=f'{nm} fit')
		ax.set_xscale('log'); ax.set_title(f'{name} ({len(ev)} LR cuts)', fontsize=9); ax.set_xlabel('step')
		ax.legend(fontsize=6)
	fig.suptitle('Total val loss vs optimiser steps (dotted = LR halvings); fits extrapolated to 10x steps')
	fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig_val_loss.png'), dpi=110)
	json.dump(out, open(os.path.join(OUT, 'loss_curves.json'), 'w'), indent=1)

	L = ['| run | ep | steps | LR cuts (epochs) | final lr | best ep | val Δ last 5 | val Δ last 10 | train Δ last 5 | val − train loss, ep10 → last | better fit (AIC / hold-out) | L∞ power / exp | val at 2× / 5× / 10× steps (power, 95 %) |',
		 '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
	for n, r in out.items():
		f = r['fits_total_val_loss']
		tl = np.array(r['train_loss'])
		trd = rel_impr(tl, 5)
		ev = ', '.join(str(int(round(e['epoch']))) for e in r['lr_reductions']) or '—'
		cuts = f"{len(r['lr_reductions'])} ({ev})" if r['schedule'] != 'cosine' else f"cosine, no plateau (annealed to {r['lr_final'] / r['lr_peak']:.0%} of peak)"
		gap = [v - t for v, t in zip(r['val']['loss'], r['train_loss'])]
		gaps = f"{gap[min(9, len(gap) - 1)]:+.3f} → {gap[-1]:+.3f}"
		p = f['power'] if f else {}
		e = f['exp'] if f else {}
		ext = ' / '.join(f"{p['extrap'][m]['point']:.3f} [{p['extrap'][m]['lo95']:.3f}, {p['extrap'][m]['hi95']:.3f}]"
						 for m in ('2x', '5x', '10x')) if 'extrap' in p else 'n/a'
		def pc(x):
			return 'n/a' if x is None else f'{100 * x:+.2f} %'
		L.append(f"| {n} | {r['epochs_logged']} | {r['steps']} | {cuts} | {r['lr_final']:.1e} | {r['best_epoch']:g} | "
				 f"{pc(r['rel_impr_last5']['loss'])} | {pc(r['rel_impr_last10']['loss'])} | {pc(trd)} | {gaps} | "
				 f"{f['better_aic'] if f else '-'} / {f['better_holdout'] if f else '-'} | "
				 f"{p.get('L_inf', float('nan')):.3f} / {e.get('L_inf', float('nan')):.3f} | {ext} |")
	L += ['', '### Per-term relative val improvement, last 5 epochs (positive = lower loss)', '']
	for n, r in out.items():
		L.append(f"- **{n}**: " + ', '.join(f"{k} {100 * v:+.2f} %" for k, v in r['rel_impr_last5'].items() if v is not None))
	L += ['', '### Fit quality (total val loss): RMSE in-sample / hold-out RMSE (fit on first 2/3 of epochs)', '']
	for n, r in out.items():
		f = r['fits_total_val_loss']
		if f:
			L.append(f"- {n}: power {f['power'].get('rmse', float('nan')):.4f} / {f['power'].get('holdout_rmse', float('nan')):.4f}; "
					 f"exp {f['exp'].get('rmse', float('nan')):.4f} / {f['exp'].get('holdout_rmse', float('nan')):.4f}")
	open(os.path.join(OUT, 'loss_curves.md'), 'w').write('\n'.join(L) + '\n')
	print('\n'.join(L))


if __name__ == '__main__':
	main()
