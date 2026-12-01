""" Reverse stage 2 warm-up check (Yotam 12-01 23:35): <init encoder_final.pth> <run encoder_final.pth> <expect same|diff>.
	Compares the encoder weights tensor by tensor (bit-exact). Exit 1 if the expectation fails. """
import sys, torch
a = torch.load(sys.argv[1], map_location='cpu', weights_only=False)['state_dict']
b = torch.load(sys.argv[2], map_location='cpu', weights_only=False)['state_dict']
assert set(a) == set(b), set(a) ^ set(b)
changed = [k for k in a if not torch.equal(a[k], b[k])]
print(f'[warmup-check] {len(a)} tensors, {len(changed)} changed' + (f' (e.g. {changed[:3]})' if changed else ''))
ok = (not changed) if sys.argv[3] == 'same' else bool(changed)
print('[warmup-check]', 'PASS' if ok else 'FAIL', f'(expected {sys.argv[3]})'); sys.exit(0 if ok else 1)
