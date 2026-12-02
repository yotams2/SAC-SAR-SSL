#!/bin/bash
#SBATCH --job-name=c4p_dry
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,282,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# C4p dry run (2026-12-02 10:20; from specobj_c4_dryrun.sbatch: perplexity-10 targets, 100 steps, diff vs specobj_c4): 1. lambda_c rule on the init model (20 batches: r = |grad clip SAC| / |grad CE| on the encoder,
# lambda = 0.5 / median r) -> exp/_c4p_clip_sac_rule.json; 2. 100 steps at that lambda (log kept as exp/_c4p_dry_log.jsonl); 3. config diff vs specobj_c4.
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$HOME/sac-ssamba/env.sh"
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src
X=/scratch200/yotams2/SAC-SAR-SSL; OUT=$X/exp/_smoke_c4p
rm -rf "$OUT"
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "git $(git -C "$REPO_ROOT" rev-parse --short HEAD)$(git -C "$REPO_ROOT" diff --quiet || echo -dirty)"
source "$REPO_ROOT/scripts/specobj_args.sh"
cd "$REPO_ROOT/code"
echo "===== 1. lambda rule"
"$PYTHON" -u spec_objective_pretrain.py --tar $X/data/MicSig/simu_pretrain.tar --exp-dir "$OUT/rule" "${ARGS_C4P[@]}" --clip-sac-rule-batches 20
cp "$OUT/rule/clip_sac_rule.json" $X/exp/_c4p_clip_sac_rule.json
LAM=$("$PYTHON" -c "import json;print(json.load(open('$X/exp/_c4p_clip_sac_rule.json'))['lambda'])")
echo "===== 2. 100 steps at lambda_c $LAM"
"$PYTHON" -u spec_objective_pretrain.py --tar $X/data/MicSig/simu_pretrain.tar --exp-dir "$OUT/run" "${ARGS_C4P[@]}" --clip-sac-lambda "$LAM" --max-steps 100 --num-val 512 --log-every 10
echo "===== 3. config diff vs specobj_c4"
"$PYTHON" -u _args_diff.py "$OUT/run/args.json" "$X/exp/joint_pretrain/specobj_c4/args.json" --allow "$ALLOW_C4P_VS_C4"
cp "$OUT/run/log.jsonl" $X/exp/_c4p_dry_log.jsonl; rm -rf "$OUT"
echo "$(date) DRY RUN PASS"
