""" Divergence diagnostic (Yotam 12-12; DIAGNOSTIC ONLY): per-step internals of the MPC term and the Mamba stack.

install(model) replaces model.encoder.mpc with an instrumented copy of AMBAModel.mpc (same computation, same RNG calls,
same order) and hooks the first / middle / last Mamba layers. After each forward, take() returns and resets the stats:
  mpc_logit_{max,min,std}      over all B x 150 x 150 logits  (logit = <input patch, cpredlayer(token)>; NO temperature, = 1)
  mpc_pos_mean / mpc_neg_mean  diagonal (positive) / off-diagonal logits
  mpc_clip_max, mpc_clip_argmax  largest per-clip NCE and its position in the batch
  mpc_tgt_norm_{mean,max}      norms of the target patches (normalised input, 4 x 16 x 16 = 1024-d)
  mpc_pred_norm_{mean,max}     norms of cpredlayer outputs
  enc_out_norm_{mean,max}      token norms after the final norm (mpc pass)
  L{i}_{h,res}_absmax[_<pass>] abs max of hidden / residual leaving Mamba layer i, per pass (mpc / other = mpg, SAC)
  dtype                        dtype of the hidden states (no AMP / GradScaler in this trainer)
"""
import types

import numpy as np
import torch


def _mpc_diag(self, x, mask_patch, cluster, show_mask=False):
	# == AMBAModel.mpc (sac-ssamba/src/models/both_models.py) + statistics; computation and RNG use unchanged
	from models.both_models import RMSNorm, rms_norm_fn, layer_norm_fn
	D = self._diag
	D['_pass'] = 'mpc'
	input = self.unfold(x).transpose(1, 2)
	B = x.shape[0]
	x = self.v.patch_embed(x)
	patch_dim = input.shape[-1]
	encode_samples = torch.empty((B, mask_patch, patch_dim), device=x.device, requires_grad=False).float()
	mask_index = torch.empty((B, mask_patch), device=x.device, requires_grad=False).long()
	mask_dense = torch.ones([x.shape[0], x.shape[1], x.shape[2]], device=x.device)
	for i in range(B):
		mask_index[i] = self.gen_maskid_patch(self.num_patches, mask_patch) if cluster else self.gen_maskid_frame(self.num_patches, mask_patch)
		encode_samples[i] = input[i, mask_index[i], :].clone().detach()
		mask_dense[i, mask_index[i], :] = 0
	mask_tokens = self.mask_embed.expand(B, x.shape[1], -1)
	x = x * mask_dense + (1 - mask_dense) * mask_tokens
	cls_tokens = self.v.cls_token.expand(B, -1, -1)
	x = torch.cat((cls_tokens, x), dim=1)
	x = x + self.v.pos_embed
	x = self.v.pos_drop(x)
	residual = None
	hidden_states, residual = self._forward_mamba_layers(x, residual)
	if not self.v.fused_add_norm:
		residual = hidden_states if residual is None else residual + self.v.drop_path(hidden_states)
		hidden_states = self.v.norm_f(residual.to(dtype=self.v.norm_f.weight.dtype))
	else:
		fused_add_norm_fn = rms_norm_fn if (RMSNorm is not None and isinstance(self.v.norm_f, RMSNorm)) else layer_norm_fn
		hidden_states = fused_add_norm_fn(self.v.drop_path(hidden_states), self.v.norm_f.weight, self.v.norm_f.bias,
										  eps=self.v.norm_f.eps, residual=residual, prenorm=False, residual_in_fp32=self.v.residual_in_fp32)
	x = self.v.norm_f(hidden_states)
	pred = torch.empty((B, mask_patch, patch_dim), device=x.device).float()
	for i in range(B):
		pred[i] = self.cpredlayer(x[i, mask_index[i] + self.cls_token_num, :])
	nce = torch.tensor(0.0).to(x.device)
	correct = torch.tensor(0.0).to(x.device)
	clip_nce, lmax, lmin, s1, s2, pos, neg = [], -np.inf, np.inf, 0.0, 0.0, 0.0, 0.0
	eye = torch.eye(mask_patch, device=x.device, dtype=torch.bool)
	for i in np.arange(0, B):
		with torch.cuda.amp.autocast(enabled=False):
			total = torch.mm(encode_samples[i], torch.transpose(pred[i], 0, 1))
		correct += torch.sum(torch.eq(torch.argmax(self.softmax(total), dim=0), torch.arange(0, mask_patch, device=x.device)))
		d = torch.sum(torch.diag(self.lsoftmax(total)))
		nce += d
		with torch.no_grad():
			t = total.detach()
			clip_nce.append(float(-d) / mask_patch)
			lmax, lmin = max(lmax, float(t.max())), min(lmin, float(t.min()))
			s1 += float(t.sum()); s2 += float((t.double() ** 2).sum())
			pos += float(t[eye].sum()); neg += float(t[~eye].sum())
	acc = 1. * correct / (B * mask_patch)
	nce = nce / (-1. * B * mask_patch)
	with torch.no_grad():
		n = B * mask_patch * mask_patch
		m = s1 / n
		tn, pn = encode_samples.norm(dim=-1), pred.detach().norm(dim=-1)
		on = x.detach()[:, 1:].norm(dim=-1)
		cn = np.array(clip_nce)
		D.update(mpc_logit_max=lmax, mpc_logit_min=lmin, mpc_logit_std=float(np.sqrt(max(s2 / n - m * m, 0.0))), mpc_temperature=1.0,
				 mpc_pos_mean=pos / (B * mask_patch), mpc_neg_mean=neg / (n - B * mask_patch),
				 mpc_clip_max=float(cn.max()), mpc_clip_argmax=int(cn.argmax()), mpc_clip_top3=[int(j) for j in np.argsort(-cn)[:3]],
				 mpc_clip_top3_nce=[float(cn[j]) for j in np.argsort(-cn)[:3]], mpc_clip_median=float(np.median(cn)),
				 mpc_tgt_norm_mean=float(tn.mean()), mpc_tgt_norm_max=float(tn.max()),
				 mpc_pred_norm_mean=float(pn.mean()), mpc_pred_norm_max=float(pn.max()),
				 enc_out_norm_mean=float(on.mean()), enc_out_norm_max=float(on.max()))
	D['_pass'] = 'other'
	return acc, nce


def install(model):
	enc = model.encoder
	enc._diag = {'_pass': 'other'}
	enc.mpc = types.MethodType(_mpc_diag, enc)
	layers = enc.v.layers
	picks = sorted({0, len(layers) // 2, len(layers) - 1})

	def hook(i):
		def f(mod, inp, out):
			D = enc._diag
			h, r = (out if isinstance(out, tuple) else (out, None))
			p = D.get('_pass', 'other')
			for nm, t in (('h', h), ('res', r)):
				if t is None:
					continue
				k = f'L{i}_{nm}_absmax_{p}'
				D[k] = max(D.get(k, 0.0), float(t.detach().abs().max()))
			D['dtype'] = str(h.dtype)
		return f
	for i in picks:
		layers[i].register_forward_hook(hook(i))
	return picks


def take(model):
	D = model.encoder._diag
	out = {k: v for k, v in D.items() if not k.startswith('_')}
	model.encoder._diag = {'_pass': 'other'}
	return out
