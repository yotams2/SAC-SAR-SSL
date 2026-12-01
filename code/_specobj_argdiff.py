""" Config diff of a C1 / C2 run (args.json) vs specmono10's: shared settings must be identical; only the expected
	objective keys may be new. Exit 1 otherwise. Usage: _specobj_argdiff.py <args.json> """
import json, sys
a = json.load(open(sys.argv[1]))
ref = json.load(open('/scratch200/yotams2/SAC-SAR-SSL/exp/joint_pretrain/specmono10/args.json'))
IGNORE = {'exp_dir', 'max_steps', 'num_val', 'log_every', 'num_workers', 'ckpt_every', 'device'}
NEW_OK = {'objective', 'labels_dir', 'mask_ratio', 'mask_cols', 'dec_depth', 'dec_dim'}
REF_ONLY_OK = {'spat_ckpt', 'spec_only', 'own_scale', 'recon_lambda', 'classif_lambda', 'spec_mask_patch', 'dec_lambda',
			   'dec_loss_cols', 'spat_mask_cols', 'hsic_lambda', 'grad_share_every', 'grad_share_window', 'spat_sha256'}
bad = []
for k in sorted(set(a) | set(ref)):
	if k in IGNORE:
		continue
	if k in a and k in ref:
		if a[k] != ref[k]:
			bad.append(f'{k}: specmono10={ref[k]} new={a[k]}')
	elif k in a:
		print(f'  new key {k} = {a[k]}') if k in NEW_OK else bad.append(f'unexpected new key {k}={a[k]}')
	elif k not in REF_ONLY_OK:
		bad.append(f'missing key {k} (specmono10={ref[k]})')
print('[argdiff] shared settings identical to specmono10' if not bad else '[argdiff] DIFFERENCES:\n  ' + '\n  '.join(bad))
sys.exit(1 if bad else 0)
