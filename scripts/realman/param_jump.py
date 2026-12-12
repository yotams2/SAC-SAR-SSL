""" Divergence diagnostic (12-12): which parameters jumped between latest.pth (step 4,400) and guard_state.pth (spike weights).
Per tensor: relative weight change |W_g - W_l| / |W_l|, Adam second-moment ratio v_g / v_l (where the step-4,533 gradient landed),
and the implied last-update size. CPU.  usage: param_jump.py EXP_DIR OUT_JSON """
import json, os, sys
import torch
E, OUT = sys.argv[1], sys.argv[2]
l = torch.load(os.path.join(E, 'latest.pth'), map_location='cpu', weights_only=False)
g = torch.load(os.path.join(E, 'guard_state.pth'), map_location='cpu', weights_only=False)
names = [n for n, _ in l['model'].items()]
# optimizer state is indexed by position in the trainable parameter list (same order as model.parameters() with requires_grad)
ol, og = l['opt']['state'], g['opt']['state']
print('opt steps', l['step'], g['step'], 'state tensors', len(ol), len(og))
trainable = [n for n in names if n in dict(l['model']) and l['model'][n].dtype.is_floating_point]
rows = []
for n in trainable:
    a, b = l['model'][n].float(), g['model'][n].float()
    if a.shape != b.shape:
        continue
    rows.append(dict(name=n, numel=a.numel(), norm_4400=float(a.norm()), rel_change=float((b - a).norm() / (a.norm() + 1e-12)),
                     max_abs_change=float((b - a).abs().max())))
rows.sort(key=lambda r: -r['rel_change'])
# Adam v ratio per optimizer slot (we match slots to parameters by shape order: slot k = k-th trainable param)
vs = []
for k in sorted(og):
    if k in ol and 'exp_avg_sq' in og[k]:
        vg, vl = og[k]['exp_avg_sq'].float(), ol[k]['exp_avg_sq'].float()
        r = (vg.sum() / (vl.sum() + 1e-30)).item()
        # per-element: fraction of elements whose v grew > 10x (a gradient far above that element's history)
        fr = float(((vg > 10 * vl) & (vl > 0)).float().mean())
        mg = og[k]['exp_avg'].float()
        upd = (mg / (vg.sqrt() + 1e-8)).abs()
        vs.append(dict(slot=k, shape=list(vg.shape), v_ratio=r, frac_elem_v_x10=fr, m_over_sqrtv_max=float(upd.max()), m_over_sqrtv_mean=float(upd.mean())))
# approximate slot -> name: walk state_dict order, take the next float tensor with the slot's shape
j = 0
for r in sorted(vs, key=lambda r: r['slot']):
    while j < len(names) and (not l['model'][names[j]].dtype.is_floating_point or list(l['model'][names[j]].shape) != r['shape']):
        j += 1
    r['name~'] = names[j] if j < len(names) else '?'
    j += 1
vs.sort(key=lambda r: -r['v_ratio'])
json.dump(dict(top_rel_change=rows[:40], adam_v_top=vs[:40], n_tensors=len(rows)), open(OUT, 'w'), indent=1)
print('top relative weight change (4400 -> spike):')
for r in rows[:25]:
    print(f"  {r['rel_change']:.4f}  max|dW| {r['max_abs_change']:.4g}  |W| {r['norm_4400']:.3g}  {r['name']} ({r['numel']})")
print('top Adam v ratio (spike / 4400) per optimizer slot:')
for r in vs[:25]:
    print(f"  v x{r['v_ratio']:.1f}  elems v>10x {r['frac_elem_v_x10']:.3f}  max|m/sqrt v| {r['m_over_sqrtv_max']:.3g}  slot {r['slot']} {r['shape']} ~{r['name~']}")
