#!/bin/bash
#SBATCH --job-name=rs2segW_dry
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,282,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# rs2segW dry run (Yotam 2026-12-02 13:55). Does NOT launch training.
#  0. checks: split_ridge_r2 is invariant to a global rescale of X (α scales with tr(XᵀX)) and has a finite gradient in X;
#  1. replay: 20 steps of the rs2seg launch config with today's trainer vs the rs2seg dry run's log (2 %): cka path unchanged;
#  2. weight rule on the init model: lambda_clip (= rs2's) and lambda_segW = 0.5 / median |grad r2_seg| / |grad 10 MPG|;
#  3. launch config, 420 steps (300 warm-up + 120), held-out segment R² every 20 steps; config diff vs rs2seg's dry run
#     (only seg_penalty / seg_ridge_c / seg_lambda / seg_r2_every may differ); checkpoint kept;
#  4. §2 R² diagnostic (r2_wavlm_diag.py) on the step-420 checkpoint; PASS marker for launch_rs2seg.sh.
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$HOME/sac-ssamba/env.sh"
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src
X=/scratch200/yotams2/SAC-SAR-SSL; TAR=$X/data/MicSig/simu_pretrain.tar; P=$X/exp/ssamba_pretrain
REF=$X/exp/_smoke_rs2seg/smoke; OUT=$X/exp/_smoke_rs2segW; T=$X/exp/wavlm_targets
rm -rf "$OUT"; mkdir -p "$OUT"
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) git $(git -C "$REPO_ROOT" rev-parse --short HEAD)"
cd "$REPO_ROOT/code"
source "$REPO_ROOT/scripts/rs2seg_args.sh"
rm -f "$RS2SEGW_PASS"
SM=(--num-val 512 --num-workers 5)
echo "===== 0. checks"
"$PYTHON" - <<'PY'
import torch
from ssamba_spatial_pretrain import split_ridge_r2
torch.manual_seed(0)
Z = torch.randn(128, 16, 32, device='cuda')
X = (Z @ torch.randn(32, 768, device='cuda') + 0.3 * torch.randn(128, 16, 768, device='cuda'))
Y = Z @ torch.randn(32, 768, device='cuda') + torch.randn(128, 16, 768, device='cuda')
X, Y = X - X.mean(1, keepdim=True), Y - Y.mean(1, keepdim=True)
Y = Y / Y.reshape(-1, 768).std(0)
X.requires_grad_(True)
r = split_ridge_r2(X, Y, 0.1); r.backward()
r2 = float(split_ridge_r2(0.01 * X.detach(), Y, 0.1)); r0 = float(split_ridge_r2(torch.randn_like(X), Y, 0.1))
print(f'[ridge] related R2 {float(r):.4f}, X x 0.01 {r2:.4f}, random X {r0:.4f}, grad norm {float(X.grad.norm()):.3g}')
assert abs(float(r) - r2) < 1e-4 and torch.isfinite(X.grad).all() and float(X.grad.norm()) > 0 and float(r) > 0.3 and r0 < 0.05
PY
echo "===== 1. replay rs2seg, 20 steps"
LAM_SEG=$("$PYTHON" -c "import json;print(json.load(open('$RS2SEG_RULE'))['seg_lambda'])")
"$PYTHON" -u ssamba_spatial_pretrain.py --tar "$TAR" --exp-dir "$OUT/replay" "${RS2SEG_ARGS[@]}" --seg-lambda "$LAM_SEG" --max-steps 20 "${SM[@]}"
"$PYTHON" - "$REF" "$OUT/replay" <<'PY'
import json, sys
step = lambda d: next(json.loads(l) for l in open(f'{d}/log.jsonl') if l.startswith('{"step": 20,') and '"mpg"' in l)
a, b = step(sys.argv[1]), step(sys.argv[2])
rel = {k: abs(b[k] - a[k]) / abs(a[k]) for k in ('mpg', 'mpc', 'sac', 'cka_L5', 'cka_L13', 'cka_seg', 'loss')}
ok = all(v <= 0.02 for v in rel.values())
print('[replay]', {k: f'{v:.2%}' for k, v in rel.items()}, 'PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)
PY
echo "===== 2. weight rule (ridge), ipd16_sac"
"$PYTHON" -u ssamba_spatial_pretrain.py --tar "$TAR" --exp-dir "$OUT/rule" --sac-lambda 0.02 --init-encoder "$P/ipd16_sac/encoder_final.pth" \
	--hsic-targets "$T" --hsic-layers 5,13 --seg-targets "$T" --seg-layer 13 --seg-penalty ridge --seg-ridge-c 0.1 --hsic-rule-batches 20 --num-workers 5
cp "$OUT/rule/hsic_rule.json" "$RS2SEGW_RULE"
"$PYTHON" - "$RS2SEGW_RULE" "$LAM_CLIP" <<'PY'
import json, sys
r = json.load(open(sys.argv[1])); lc = float(sys.argv[2])
print(f"[rule] lambda_clip {r['lambda']:.5f} (rs2 {lc:.5f}, {abs(r['lambda'] / lc - 1):.2%}), lambda_segW {r['seg_lambda']:.5f} "
      f"(median r_seg {r['r_seg_median']:.4g}); before: cka_full_L5 {r['cka_full_L5']:.4f} L13 {r['cka_full_L13']:.4f} seg {r['cka_full_seg']:.4f}")
sys.exit(0 if abs(r['lambda'] / lc - 1) <= 0.02 else 1)
PY
LAM_W=$("$PYTHON" -c "import json;print(json.load(open('$RS2SEGW_RULE'))['seg_lambda'])")
echo "===== 3. launch config, 420 steps (300 warm-up + 120), lambda_clip $LAM_CLIP lambda_segW $LAM_W"
"$PYTHON" -u ssamba_spatial_pretrain.py --tar "$TAR" --exp-dir "$OUT/smoke" "${RS2SEGW_ARGS[@]}" --seg-lambda "$LAM_W" --seg-r2-every 20 --max-steps 420 --log-every 20 "${SM[@]}"
"$PYTHON" -u _args_diff.py "$OUT/smoke/args.json" "$REF/args.json" --allow seg_penalty,seg_ridge_c,seg_lambda,seg_r2_every
"$PYTHON" - "$OUT/smoke/log.jsonl" <<'PY'
import json, sys
for l in open(sys.argv[1]):
	r = json.loads(l)
	if 'val' in r:
		print('[val]', {k: round(v, 4) for k, v in r['val'].items()})
	else:
		print(f"[train] step {r['step']}: mpg {r['mpg']:.4f} mpc {r['mpc']:.4f} acc {r['acc']:.3f} sac {r['sac']:.4f} cka_L5 {r['cka_L5']:.4f} "
		      f"cka_L13 {r['cka_L13']:.4f} cka_seg {r['cka_seg']:.4f} r2_seg(in-batch) {r['r2_seg']:.4f} heldout R2 {r.get('r2_heldout_seg', float('nan')):.4f} "
		      f"(vw {r.get('r2_heldout_seg_vw', float('nan')):.4f}) loss {r['loss']:.4f} ({r['s_per_step']:.2f} s/step)")
PY
rm -f "$OUT"/*/latest.pth "$OUT"/replay/*.pth "$OUT"/smoke/best_encoder.pth
echo "===== 4. §2 R² diagnostic on the step-420 checkpoint"
"$PYTHON" -u r2_wavlm_diag.py --out $X/exp/_r2diag/r2diag_2026-12-02.jsonl --ckpt rs2segW_step420="$OUT/smoke/encoder_final.pth"
echo "lambda_clip $LAM_CLIP lambda_segW $LAM_W job ${SLURM_JOB_ID:-local} $(date)" > "$RS2SEGW_PASS"
echo "$(date) DRY RUN PASS (lambda_clip $LAM_CLIP, lambda_segW $LAM_W)"
