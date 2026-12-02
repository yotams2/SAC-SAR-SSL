#!/bin/bash
#SBATCH --job-name=c3_variants_dry
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,282,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# C3 target-variant dry runs (Yotam 2026-12-02 09:45): 100 steps each of C3A (std), C3B (nc0cmvn), C3BM (nc0cmvn + same-clip
# mask), perplexity 30; logs eff_nb, sac vs log 1023, grad norm, same-clip mass (mean, p90); config diff vs specobj_c2.
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$HOME/sac-ssamba/env.sh"
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src
X=/scratch200/yotams2/SAC-SAR-SSL
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "git $(git -C "$REPO_ROOT" rev-parse --short HEAD)$(git -C "$REPO_ROOT" diff --quiet || echo -dirty)"
source "$REPO_ROOT/scripts/specobj_args.sh"
cd "$REPO_ROOT/code"
for ARM in ${ARMS:-C3A C3B C3BM}; do
	OUT=$X/exp/_smoke_c3var_${ARM}; rm -rf "$OUT"
	eval "A=(\"\${ARGS_${ARM}[@]}\")"; eval "ALLOW=\${ALLOW_${ARM}}"
	echo "===== $ARM: ${A[*]}"
	"$PYTHON" -u spec_objective_pretrain.py --tar $X/data/MicSig/simu_pretrain.tar --exp-dir "$OUT" "${A[@]}" --max-steps 100 --num-val 512 --log-every 10
	"$PYTHON" -u _args_diff.py "$OUT/args.json" "$X/exp/joint_pretrain/specobj_c2/args.json" --allow "$ALLOW"
	cp "$OUT/log.jsonl" "$X/exp/_c3var_${ARM}_log.jsonl"; rm -rf "$OUT"
	echo "===== $ARM PASS"
done
echo "$(date) DRY RUN PASS"
