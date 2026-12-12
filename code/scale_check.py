""" Divergence diagnostic (12-12): MPC logit scale / prediction norms / Mamba activation maxima at MATCHED epochs, forward only,
from encoder_epoch{2,5,10,20}.pth snapshots (full encoder incl. MPC head). Same 8 fixed batches x 64 RealMAN pretrain clips, same masks.
usage: scale_check.py OUT_JSON """
import json, os, random, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ssamba_spatial_pretrain as T  # noqa: E402
import ssamba_spatial  # noqa: E402
import diag_hooks  # noqa: E402
X = '/scratch200/yotams2/SAC-SAR-SSL'; E = f'{X}/exp/ssamba_pretrain'
RUNS = {'ipd16_sac_rm': [2, 5, 10, 20], 'ipd16_sac_sim2rm': [2, 5, 10, 20], 'ipd16_nosac_rm': [2, 5, 10, 20],
        'ipd16_nosac_rm_r2': [2, 5, 10], 'ipd16_nosac_rm_clip': [10]}
dev = 'cuda'
A = json.load(open(f'{E}/ipd16_nosac_rm_clip/args.json'))
ds = T.TarMicSigDataset(A['tar'], 'pretrain', A['num_train'])
ids = sorted(np.random.default_rng(7).choice(len(ds), 512, replace=False).tolist())
sig_all = torch.from_numpy(np.stack([ds[i] for i in ids]).astype(np.float32))
stft_mod = T.at_module.STFT(win_len=T.WIN_LEN, win_shift_ratio=T.WIN_SHIFT_RATIO, nfft=T.NFFT).to(dev)
model = T.SSAMBASpatialPretrain(A['mask_patch'], A['recon_lambda'], A['classif_lambda'], 0.0, A['sac_sigma'], A['sac_temp'], input_mode=A['input']).to(dev)
diag_hooks.install(model)
model.train()
KEYS = ['mpc', 'mpg', 'acc', 'mpc_logit_std', 'mpc_logit_max', 'mpc_pos_mean', 'mpc_pred_norm_mean', 'mpc_pred_norm_max', 'enc_out_norm_mean',
        'L0_h_absmax_mpc', 'L12_res_absmax_mpc', 'L23_res_absmax_mpc', 'L23_h_absmax_mpc']
res = {}
for run, eps in RUNS.items():
    for ep in eps:
        p = f'{E}/{run}/encoder_epoch{ep}.pth'
        if not os.path.exists(p):
            continue
        ck = torch.load(p, map_location='cpu', weights_only=False)
        sd = {k[len(ssamba_spatial.SPATIAL_PREFIX):]: v for k, v in ck['state_dict'].items() if k.startswith(ssamba_spatial.SPATIAL_PREFIX)}
        model.encoder.load_state_dict(sd, strict=True)
        model.in_mean.copy_(torch.tensor(ck['meta']['in_mean']).view_as(model.in_mean)); model.in_std.copy_(torch.tensor(ck['meta']['in_std']).view_as(model.in_std))
        acc = {}
        with torch.no_grad():
            for b in range(8):
                random.seed(1000 + b); torch.manual_seed(1000 + b)
                _, reim = T.stft_reim(stft_mod, sig_all[b * 64:(b + 1) * 64].to(dev))
                out = model(reim)
                d = {**{k: float(v) for k, v in out.items()}, **diag_hooks.take(model)}
                for k in KEYS:
                    acc.setdefault(k, []).append(d[k])
        r = {k: float(np.mean(v)) for k, v in acc.items()}
        r['L23_res_absmax_mpc_max'] = float(np.max(acc['L23_res_absmax_mpc']))
        res[f'{run}@ep{ep}'] = r
        print(f'{run:22s} ep{ep:<3d}' + ' '.join(f'{k} {r[k]:.3g}' for k in KEYS), flush=True)
json.dump(res, open(sys.argv[1], 'w'), indent=1)
