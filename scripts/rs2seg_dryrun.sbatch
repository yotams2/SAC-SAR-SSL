#!/bin/bash
#SBATCH --job-name=rs2seg_dry
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,282,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# rs2seg dry run (Yotam 2026-12-02 12:45). Does NOT launch training.
#  0. checks: alignment table (wavlm_seg_pool info_seg.json); token layout (a perturbation confined to STFT frames
#     16c..16c+15 moves only the patch embeddings of time column c); debiased_cka_feat == SwapPretrain.debiased_cka;
#  1. replay: 20 steps of rs2ft_raw's exact config with today's trainer, step-20 losses vs its log (2 %): default path unchanged;
#  2. weight rule on the init model (ipd16_sac encoder_final, 20 batches): lambda_clip (must reproduce rs2's 0.1087) and
#     lambda_seg = 0.5 / median |grad cka_seg| / |grad 10 MPG|; full-val clip + seg CKA before -> _rs2seg_rule.json;
#  3. launch config, 420 steps = the 300-step head-only warm-up + 120 trained steps (num-val 512): cka_seg / clip CKAs /
#     base losses every 20 steps, val + full-val CKAs at the end; config diff vs rs2ft_raw (only seg_* keys may differ).
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$HOME/sac-ssamba/env.sh"
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src
X=/scratch200/yotams2/SAC-SAR-SSL; TAR=$X/data/MicSig/simu_pretrain.tar; P=$X/exp/ssamba_pretrain
REF=$P/rs2ft_raw; OUT=$X/exp/_smoke_rs2seg; T=$X/exp/wavlm_targets
rm -rf "$OUT"; mkdir -p "$OUT"
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
cd "$REPO_ROOT/code"
source "$REPO_ROOT/scripts/rs2seg_args.sh"
SM=(--num-val 512 --num-workers 5)
echo "===== 0. checks"
"$PYTHON" - "$T" <<'PY'
import json, sys, torch
sys.argv = sys.argv[:2]
from ssamba_spatial_pretrain import debiased_cka_feat, SSAMBASpatialPretrain
from swap_pretrain import SwapPretrain
a = json.load(open(f'{sys.argv[1]}/info_seg.json'))['alignment']
print('[align]', json.dumps(a))
torch.manual_seed(0)
for name, (x, y) in {'indep': (torch.randn(512, 768), torch.randn(512, 768)),
                     'related': (lambda z: (z @ torch.randn(64, 768), z @ torch.randn(64, 300) + 0.5 * torch.randn(512, 300)))(torch.randn(512, 64))}.items():
	x, y = x.cuda(), y.cuda()
	c1, c2 = float(SwapPretrain.debiased_cka(x.double(), y.double())), float(debiased_cka_feat(x, y))
	print(f'[cka] {name}: pairwise {c1:.6f} feature-space {c2:.6f}'); assert abs(c1 - c2) < 1e-4
m = SSAMBASpatialPretrain(150, 10, 1, 0.02, 0.613, 0.15).cuda().eval()
pe = m.encoder.v.patch_embed
with torch.no_grad():
	base = pe(torch.zeros(1, 4, 256, 256, device='cuda'))
	for c in (0, 5, 15):
		Xp = torch.zeros(1, 4, 256, 256, device='cuda'); Xp[..., 16 * c:16 * c + 16] = torch.randn(1, 4, 256, 16, device='cuda')
		d = (pe(Xp) - base).abs().sum(-1)[0]  # (256,)
		moved = torch.nonzero(d > 1e-6).flatten()
		ok = bool((moved % 16 == c).all()) and len(moved) == 16
		print(f'[layout] perturb STFT frames {16 * c}..{16 * c + 15}: moved tokens {moved.tolist()} -> time column {c} {"OK" if ok else "FAIL"}'); assert ok
PY
echo "===== 1. replay rs2ft_raw, 20 steps"
"$PYTHON" -u ssamba_spatial_pretrain.py --tar "$TAR" --exp-dir "$OUT/replay" "${RS2_ARGS[@]}" --hsic-layers 5,13 --hsic-lambda "$LAM_CLIP" --max-steps 20 "${SM[@]}"
"$PYTHON" - "$REF" "$OUT/replay" <<'PY'
import json, sys
step = lambda d: next(json.loads(l) for l in open(f'{d}/log.jsonl') if l.startswith('{"step": 20,') and '"mpg"' in l)
a, b = step(sys.argv[1]), step(sys.argv[2])
rel = {k: abs(b[k] - a[k]) / abs(a[k]) for k in ('mpg', 'mpc', 'sac', 'cka_L5', 'cka_L13', 'loss')}
ok = all(v <= 0.02 for v in rel.values())
print('[replay]', {k: f'{v:.2%}' for k, v in rel.items()}, 'PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)
PY
echo "===== 2. weight rule + CKA before, ipd16_sac"
"$PYTHON" -u ssamba_spatial_pretrain.py --tar "$TAR" --exp-dir "$OUT/rule" --sac-lambda 0.02 --init-encoder "$P/ipd16_sac/encoder_final.pth" \
	--hsic-targets "$T" --hsic-layers 5,13 --seg-targets "$T" --seg-layer 13 --hsic-rule-batches 20 --num-workers 5
cp "$OUT/rule/hsic_rule.json" "$RS2SEG_RULE"
"$PYTHON" - "$RS2SEG_RULE" "$LAM_CLIP" <<'PY'
import json, sys
r = json.load(open(sys.argv[1])); lc = float(sys.argv[2])
print(f"[rule] lambda_clip {r['lambda']:.5f} (rs2 {lc:.5f}, {abs(r['lambda'] / lc - 1):.2%}), lambda_seg {r['seg_lambda']:.5f}; "
      f"before: cka_full_L5 {r['cka_full_L5']:.4f} L13 {r['cka_full_L13']:.4f} seg {r['cka_full_seg']:.4f}")
sys.exit(0 if abs(r['lambda'] / lc - 1) <= 0.02 else 1)
PY
LAM_SEG=$("$PYTHON" -c "import json;print(json.load(open('$RS2SEG_RULE'))['seg_lambda'])")
echo "===== 3. launch config, 420 steps (300 warm-up + 120), lambda_clip $LAM_CLIP lambda_seg $LAM_SEG"
"$PYTHON" -u ssamba_spatial_pretrain.py --tar "$TAR" --exp-dir "$OUT/smoke" "${RS2SEG_ARGS[@]}" --seg-lambda "$LAM_SEG" --max-steps 420 --log-every 20 "${SM[@]}"
"$PYTHON" -u _args_diff.py "$OUT/smoke/args.json" "$REF/args.json" --allow seg_targets,seg_layer,seg_lambda
"$PYTHON" - "$OUT/smoke/log.jsonl" <<'PY'
import json, sys
for l in open(sys.argv[1]):
	r = json.loads(l)
	if 'val' in r:
		print('[val]', {k: round(v, 4) for k, v in r['val'].items()})
	else:
		print(f"[train] step {r['step']}: mpg {r['mpg']:.4f} mpc {r['mpc']:.4f} acc {r['acc']:.3f} sac {r['sac']:.4f} "
		      f"cka_L5 {r['cka_L5']:.4f} cka_L13 {r['cka_L13']:.4f} cka_seg {r['cka_seg']:.4f} loss {r['loss']:.4f} ({r['s_per_step']:.2f} s/step)")
PY
rm -f "$OUT"/*/*.pth
echo "$(date) DRY RUN PASS (lambda_clip $LAM_CLIP, lambda_seg $LAM_SEG)"
