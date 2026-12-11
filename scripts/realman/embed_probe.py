"""RealMAN pilot step 2 (decisions 2026-12-09 08:08): frozen pooled embeddings of the probe tar (build_probe.py) for one model.
Readouts = the ones our earlier frozen checks used for each family, unchanged:
  ipd16_*   pretrain_probe._ipd16_batch(.., 'sc2'): pretraining input path, CLS dropped, mean over all real patches (D 768)
            (= cue-atlas / BMLD readout); 'ipd16_random' = untrained, ipd16_nosac's channel stats (as the BMLD row)
  gramt     labhamlet/gramt-binaural-frame via pretrain_probe._gramt_batch(.., 'spatial') (last layer, real tokens, D 6,144)
  pinnanet  labhamlet/PinnaNet via the same readout (loudness normalisation ON, as decided 12-07)
  ccsr / ccsr_sac  Interspeech SAR-SSL MC-Conformer (02041034 CCSR-only / 02010901 CCSR+SAC): STFTLearner.data_preprocess ->
            SARSSL spatial encoder, mean over time patches (= sarssl_pemb.py; D 256). Sim-only pretraining (no RealMAN overlap).
HF weights from the local cache only (offline). Out: <OUT_DIR>/<model>.npz (Z per split, ids) + <model>.json.
usage: python embed_probe.py PROBE_TAR OUT_DIR MODEL [--smoke N]
"""
import io, json, os, sys, tarfile, time
os.environ.setdefault('HF_HUB_OFFLINE', '1')
import numpy as np, soundfile as sf, torch

sys.path.insert(0, os.path.expanduser('~/sac-ssamba/src')); sys.path.insert(0, os.path.expanduser('~/sac-ssamba/src/binaural_dual_stream_sac'))
sys.path.insert(0, os.path.expanduser('~/SAC-SAR-SSL/code'))
ENC = '/scratch200/yotams2/SAC-SAR-SSL/exp/ssamba_pretrain'
CCSR = {'ccsr': '/scratch200/yotams2/SAC-SAR-SSL/exp/pretrain/sarssl_02041034_r1129',
        'ccsr_sac': '/scratch200/yotams2/SAC-SAR-SSL/exp/pretrain/sarssl_02010901_r1129'}
FS, NS = 16000, 65792


def build(model, dev):
	import pretrain_probe as pp
	probe = pp.PretrainProbe.__new__(pp.PretrainProbe); probe.device = dev
	if model in CCSR:
		import model as at_model, learner as at_learner
		nf, nt = 256, int((4.112 * FS - 512 * 0.5) / (512 * 0.5))
		net = at_model.SARSSL(sig_shape=(nf, nt, 2, 2), pretrain=False, device='cpu', downstream_token='all', downstream_head='mlp',
		                      downstream_embed='spat', downstream_dlabel=1, spec_dembed=512, spat_dembed=256, spectral_enc_input='all',
		                      hierarchical=False, split_spatial_encoder=False, diff_feat_selection=False)
		lrn = at_learner.STFTLearner(net, win_len=512, win_shift_ratio=0.5, nfft=512, fre_used_ratio=1, fs=FS, task='TDOA', ch_mode='M')
		lrn.cpu()  # as sarssl_pemb.py (sets the learner's device); CCSR runs on CPU (D 256, small)
		dev = 'cpu'
		ck = torch.load(f'{CCSR[model]}/best_model.tar', map_location='cpu')['model']
		need = [k for k in net.state_dict() if k.startswith('spat_encoder.')]
		assert not [k for k in need if k not in ck], 'spatial-encoder keys missing'
		lrn.load_checkpoint_best(checkpoints_dir=CCSR[model], as_all_state=False, param_frozen=True)
		sd = net.state_dict()
		assert all(torch.equal(sd[k].cpu(), ck[k].to(sd[k].dtype)) for k in need), 'spatial-encoder weights not loaded'
		net.to(dev).eval()
		def fn(ws):
			x = torch.stack([w.T for w in ws]).to(dev)  # (nb, N, 2)
			inp = lrn.data_preprocess(x)[0]
			return net(inp)[1]
		return fn, {'ckpt': CCSR[model], 'readout': 'sarssl_pemb (spatial encoder, mean over time patches)'}
	if model in ('gramt', 'pinnanet'):
		if model == 'pinnanet':
			from gramt_wrapper import PinnaNetEncoder
			enc = PinnaNetEncoder('labhamlet/PinnaNet').to(dev).eval()
		else:
			from gramt_wrapper.gramt_encoder import GRAMTEncoder
			enc = GRAMTEncoder(model_id='labhamlet/gramt-binaural-frame').to(dev).eval()
		return (lambda ws: probe._gramt_batch(enc, ws, 'spatial')), {'hf': 'labhamlet/PinnaNet' if model == 'pinnanet' else 'labhamlet/gramt-binaural-frame',
		                                                            'readout': "pretrain_probe._gramt_batch(.., 'spatial')"}
	import common.utils_module as at_module
	probe._ipd16_stft = at_module.STFT(win_len=512, win_shift_ratio=0.5, nfft=512).to(dev)
	if model == 'ipd16_random':
		ds = pp.load_ipd16_model('random', dev, template_ckpt=f'{ENC}/ipd16_nosac/encoder_final.pth'); ck = 'random (ipd16_nosac stats)'
	else:
		base, _, ep = model.partition('@')  # 'label@ep10' -> encoder_epoch10.pth (exploratory 12-12)
		ck = f'{ENC}/{base}/encoder_epoch{ep[2:]}.pth' if ep else f'{ENC}/{model}/encoder_final.pth'
		ds = pp.load_ipd16_model(ck, dev)
	ds.eval()
	return (lambda ws: probe._ipd16_batch(ds, ws, 'sc2')), {'ckpt': ck, 'readout': "pretrain_probe._ipd16_batch(.., 'sc2') mean pooling"}


def main():
	tar, out_dir, model = sys.argv[1:4]
	smoke = int(sys.argv[sys.argv.index('--smoke') + 1]) if '--smoke' in sys.argv else 0
	dev = 'cuda' if torch.cuda.is_available() else 'cpu'
	torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
	torch.manual_seed(0)
	os.makedirs(out_dir, exist_ok=True)
	meta = [json.loads(l) for l in open(tar + '.meta.jsonl') if l.strip()]
	fn, info = build(model, dev)
	Z, ids, t0 = {}, {}, time.time()
	with tarfile.open(tar) as tf, torch.no_grad():
		mem = {m.name: m for m in tf.getmembers()}
		for split in ('train', 'val', 'test', 'test_ctx'):
			rows = [m for m in meta if m['split'] == split][: smoke or None]
			out = []
			for b in range(0, len(rows), 32):
				ws = []
				for r in rows[b:b + 32]:
					x, sr = sf.read(io.BytesIO(tf.extractfile(mem[f"{split}/{r['i']}.wav"]).read()), dtype='float32')
					assert sr == FS and x.shape == (NS, 2), x.shape
					ws.append(torch.from_numpy(x).T.contiguous())
				out.append(fn(ws).float().cpu().numpy())
			Z[split] = np.concatenate(out).astype(np.float32) if out else np.zeros((0, 1), np.float32)
			ids[split] = np.array([r['i'] for r in rows])
			assert np.isfinite(Z[split]).all(), (split, 'non-finite')
			print(f'[{model}] {split}: {Z[split].shape} ({time.time() - t0:.0f} s)', flush=True)
	tag = model.replace('@', '_') + ('_smoke' if smoke else '')
	dst = os.path.join(out_dir, f'{tag}.npz')
	with open(dst + '.part', 'wb') as fh:  # atomic: other jobs' probe step globs *.npz
		np.savez(fh, **{f'Z_{k}': v for k, v in Z.items()}, **{f'ids_{k}': v for k, v in ids.items()})
	os.replace(dst + '.part', dst)
	json.dump(dict(model=model, device=dev, seconds=time.time() - t0, dim=int(Z['train'].shape[1]), n={k: len(v) for k, v in Z.items()}, **info),
	          open(os.path.join(out_dir, f'{tag}.json'), 'w'), indent=1)
	print(f'[{model}] saved {tag} in {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
	main()
