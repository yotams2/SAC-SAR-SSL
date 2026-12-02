""" Config diff: <new args.json> vs <reference args.json>; only keys in --allow may differ (plus run-local keys).
	Exit 1 on any other difference. Usage: _args_diff.py <new> <ref> --allow seed[,k2...] [--absent-default k=v[,k2=v2]]
	--absent-default (12-02): a key ABSENT from the reference (added to the trainer after the reference ran) counts as v,
	the trainer's default, i.e. the code path the reference ran; a key present in the reference is compared as is. """
import argparse, json, sys
ap = argparse.ArgumentParser(); ap.add_argument('new'); ap.add_argument('ref'); ap.add_argument('--allow', default=''); ap.add_argument('--absent-default', default='')
a = ap.parse_args()
new, ref = json.load(open(a.new)), json.load(open(a.ref))
LOCAL = {'exp_dir', 'max_steps', 'num_val', 'log_every', 'num_workers', 'ckpt_every', 'device'}
allow = set(filter(None, a.allow.split(',')))
def _val(v):
	try: return json.loads(v)
	except ValueError: return v
for kv in filter(None, a.absent_default.split(',')):
	k, v = kv.split('=', 1)
	if k not in ref: ref[k] = _val(v); print(f'  reference lacks {k}: taken as the trainer default {ref[k]!r}')
diff = [k for k in sorted(set(new) | set(ref)) if k not in LOCAL and new.get(k, '<absent>') != ref.get(k, '<absent>')]
for k in diff:
	print(f"  {'allowed' if k in allow else 'NOT ALLOWED'}: {k}: ref={ref.get(k, '<absent>')} new={new.get(k, '<absent>')}")
bad = [k for k in diff if k not in allow]
print('[args_diff] OK: only allowed keys differ' if not bad else f'[args_diff] FAIL: {bad}')
sys.exit(1 if bad else 0)
