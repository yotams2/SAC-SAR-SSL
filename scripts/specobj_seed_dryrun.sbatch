#!/bin/bash
#SBATCH --job-name=specobj_seed_dry
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,282,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Seed-replicate dry run (2026-12-01): 40 steps of <arm> (C1 | C2, args from specobj_args.sh) with --seed <seed>, then the
# config diff vs the seed-1 run's args.json: only 'seed' may differ. Usage: sbatch specobj_seed_dryrun.sbatch <C1|C2> <seed> <ref run>
set -euo pipefail
ARM=$1 SEED=$2 REF=$3
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$HOME/sac-ssamba/env.sh"
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src
X=/scratch200/yotams2/SAC-SAR-SSL; OUT=$X/exp/_smoke_specobj_seed_${ARM}_${SEED}
rm -rf "$OUT"
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
source "$REPO_ROOT/scripts/specobj_args.sh"
eval "A=(\"\${ARGS_${ARM}[@]}\")"
case $ARM in C4|C4P) A+=(--clip-sac-lambda "$(python3 -c "import json;print(json.load(open('/scratch200/yotams2/SAC-SAR-SSL/exp/_${ARM,,}_clip_sac_rule.json'))['lambda'])")") ;; esac  # C4 / C4p seed 2 (12-02): seed 1's lambda_c
cd "$REPO_ROOT/code"
"$PYTHON" -u spec_objective_pretrain.py --tar $X/data/MicSig/simu_pretrain.tar --exp-dir "$OUT" "${A[@]}" --seed "$SEED" --max-steps 40 --num-val 512 --log-every 10
D=; [ "$ARM" = C4 ] && D=clip_target=median,clip_perplexity=10.0  # 12-02: keys added for C4p after C4 s1 ran (defaults = C4's code path)
"$PYTHON" -u _args_diff.py "$OUT/args.json" "$X/exp/joint_pretrain/$REF/args.json" --allow seed --absent-default "$D"
rm -rf "$OUT"
echo "$(date) DRY RUN PASS"
