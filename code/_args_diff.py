""" Config diff: <new args.json> vs <reference args.json>; only keys in --allow may differ (plus run-local keys).
	Exit 1 on any other difference. Usage: _args_diff.py <new> <ref> --allow seed[,k2...] """
import argparse, json, sys
ap = argparse.ArgumentParser(); ap.add_argument('new'); ap.add_argument('ref'); ap.add_argument('--allow', default='')
a = ap.parse_args()
new, ref = json.load(open(a.new)), json.load(open(a.ref))
LOCAL = {'exp_dir', 'max_steps', 'num_val', 'log_every', 'num_workers', 'ckpt_every', 'device'}
allow = set(filter(None, a.allow.split(',')))
diff = [k for k in sorted(set(new) | set(ref)) if k not in LOCAL and new.get(k, '<absent>') != ref.get(k, '<absent>')]
for k in diff:
	print(f"  {'allowed' if k in allow else 'NOT ALLOWED'}: {k}: ref={ref.get(k, '<absent>')} new={new.get(k, '<absent>')}")
bad = [k for k in diff if k not in allow]
print('[args_diff] OK: only allowed keys differ' if not bad else f'[args_diff] FAIL: {bad}')
sys.exit(1 if bad else 0)
