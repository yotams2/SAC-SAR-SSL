#!/bin/bash
#SBATCH --job-name=specobj_arm_dry
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,282,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# New RQ3 arm dry run (2026-12-02): 40 steps of <arm> (C2IT2 | C3, args from specobj_args.sh), then the config diff vs
# specobj_c2's args.json: only ALLOW_<arm> keys may differ. Usage: sbatch specobj_arm_dryrun.sbatch <C2IT2|C3>
set -euo pipefail
ARM=$1
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$HOME/sac-ssamba/env.sh"
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src
X=/scratch200/yotams2/SAC-SAR-SSL; OUT=$X/exp/_smoke_specobj_arm_${ARM}
rm -rf "$OUT"
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "git $(git -C "$REPO_ROOT" rev-parse --short HEAD)$(git -C "$REPO_ROOT" diff --quiet || echo -dirty)"
source "$REPO_ROOT/scripts/specobj_args.sh"
eval "A=(\"\${ARGS_${ARM}[@]}\")"; eval "ALLOW=\${ALLOW_${ARM}}"
cd "$REPO_ROOT/code"
"$PYTHON" -u spec_objective_pretrain.py --tar $X/data/MicSig/simu_pretrain.tar --exp-dir "$OUT" "${A[@]}" --max-steps 40 --num-val 512 --log-every 10
"$PYTHON" -u _args_diff.py "$OUT/args.json" "$X/exp/joint_pretrain/specobj_c2/args.json" --allow "$ALLOW"
rm -rf "$OUT"
echo "$(date) DRY RUN PASS"
