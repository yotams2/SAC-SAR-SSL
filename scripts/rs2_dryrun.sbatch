#!/bin/bash
#SBATCH --job-name=rs2_dry
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,282,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Reverse stage 2 (b) dry run (2026-12-01). VARIANT=<name> HSIC=("--hsic-layers 5,13 [--hsic-resid]") via env:
#  1. replay: 20 steps of ipd16_sac's config with today's trainer, step-20 losses vs its log (2 % / 0.02): default path unchanged;
#  2. weight rule on the init model (ipd16_sac encoder_final, 20 batches): r = |grad CKA| / |grad 10 MPG|, lambda = 0.5 / median r,
#     + full-val debiased CKA of ipd16_sac (before) -> exp/ssamba_pretrain/_rs2_rule_<VARIANT>.json;
#  3. full-val CKA of ipd16_nosac (before, reference);
#  4. warm-up: 20 steps of the launch config (warm-up 300 > 20): the encoder must be bit-identical to ipd16_sac's;
#  5. 40 steps with the warm-up shortened to 20: the encoder must change after it (unfreeze works);
#     config diff of the launch config vs ipd16_sac (only init_encoder, hsic_*, nepoch, warmup_head_steps, snapshot_epochs).
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$HOME/sac-ssamba/env.sh"
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src
X=/scratch200/yotams2/SAC-SAR-SSL; TAR=$X/data/MicSig/simu_pretrain.tar; P=$X/exp/ssamba_pretrain
REF=$P/ipd16_sac; OUT=$X/exp/_smoke_rs2_${VARIANT:?}; T=$X/exp/wavlm_targets
read -r -a H <<< "${HSIC:?}"
rm -rf "$OUT"; mkdir -p "$OUT"
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1); variant $VARIANT: ${H[*]}"
cd "$REPO_ROOT/code"
SM=(--num-val 512 --num-workers 5)
echo "===== 1. replay ipd16_sac, 20 steps"
"$PYTHON" -u ssamba_spatial_pretrain.py --tar "$TAR" --exp-dir "$OUT/replay" --sac-lambda 0.02 --max-steps 20 "${SM[@]}"
"$PYTHON" - "$REF" "$OUT/replay" <<'PY'
import json, sys
step = lambda d: next(json.loads(l) for l in open(f'{d}/log.jsonl') if l.startswith('{"step": 20,') and '"mpg"' in l)
a, b = step(sys.argv[1]), step(sys.argv[2])
rel = {k: abs(b[k] - a[k]) / abs(a[k]) for k in ('mpg', 'mpc', 'sac', 'loss')}
ok = all(v <= 0.02 for v in rel.values()) and abs(b['acc'] - a['acc']) <= 0.02
print('[replay]', {k: f'{v:.2%}' for k, v in rel.items()}, f"acc {abs(b['acc'] - a['acc']):.4f}", 'PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)
PY
echo "===== 2. weight rule + CKA before, ipd16_sac"
"$PYTHON" -u ssamba_spatial_pretrain.py --tar "$TAR" --exp-dir "$OUT/rule" --sac-lambda 0.02 --init-encoder "$REF/encoder_final.pth" \
	--hsic-targets "$T" "${H[@]}" --hsic-rule-batches 20 --num-workers 5
cp "$OUT/rule/hsic_rule.json" "$P/_rs2_rule_${VARIANT}.json"
LAM=$("$PYTHON" -c "import json;print(json.load(open('$P/_rs2_rule_${VARIANT}.json'))['lambda'])")
echo "===== 3. CKA before, ipd16_nosac"
"$PYTHON" -u ssamba_spatial_pretrain.py --tar "$TAR" --exp-dir "$OUT/nosac" --init-encoder "$P/ipd16_nosac/encoder_final.pth" \
	--hsic-targets "$T" "${H[@]}" --max-steps 0 --num-workers 5
cp "$OUT/nosac/hsic_rule.json" "$P/_rs2_cka_ipd16nosac_${VARIANT}.json"
source "$REPO_ROOT/scripts/rs2_args.sh"
echo "===== 4. launch config, 20 steps inside the warm-up, lambda $LAM"
"$PYTHON" -u ssamba_spatial_pretrain.py --tar "$TAR" --exp-dir "$OUT/warm" "${RS2_ARGS[@]}" "${H[@]}" --hsic-lambda "$LAM" --max-steps 20 --log-every 10 "${SM[@]}"
"$PYTHON" -u _rs2_warmup_check.py "$REF/encoder_final.pth" "$OUT/warm/encoder_final.pth" same
"$PYTHON" -u _args_diff.py "$OUT/warm/args.json" "$REF/args.json" --allow init_encoder,hsic_targets,hsic_layers,hsic_resid,hsic_lambda,hsic_rule_batches,nepoch,warmup_head_steps,snapshot_epochs,input  # input: added 11-30, default ipd = ipd16 (what ipd16_sac ran)
echo "===== 5. 40 steps, warm-up shortened to 20 (unfreeze check)"
"$PYTHON" -u ssamba_spatial_pretrain.py --tar "$TAR" --exp-dir "$OUT/smoke" "${RS2_ARGS[@]}" "${H[@]}" --hsic-lambda "$LAM" --warmup-head-steps 20 --max-steps 40 --log-every 10 "${SM[@]}"
"$PYTHON" -u _rs2_warmup_check.py "$REF/encoder_final.pth" "$OUT/smoke/encoder_final.pth" diff
rm -rf "$OUT"
echo "$(date) DRY RUN PASS (lambda $LAM)"
