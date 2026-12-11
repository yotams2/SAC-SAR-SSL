#!/bin/bash
#SBATCH --job-name=ssamba_spat_pre
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,376]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out

# Spatial SSAMBA pretraining (code/ssamba_spatial_pretrain.py) on the SAR-SSL simulated pretraining set, 50k clips,
# read from the tar made by scripts/stage_simu_pretrain.sbatch. Runs in the sac-ssamba venv (mamba_ssm).
#
# Usage, from the SAC-SAR-SSL root:  sbatch scripts/ssamba_spatial_pretrain.sbatch <label> [ssamba_spatial_pretrain.py args]
#   EXCLUDE=<nodelist> (11-30): also passed to the chained pieces (give the same list to the first sbatch).
#   e.g. sbatch scripts/ssamba_spatial_pretrain.sbatch ipd16_nosac
#        sbatch scripts/ssamba_spatial_pretrain.sbatch ipd16_sac --sac-lambda 0.02
# Output: ${SARSSL_EXP_ROOT}/ssamba_pretrain/<label>/ (resumes from latest.pth if present).
# Chunks: the job runs in 12-h pieces (short jobs start sooner through backfill). On its first start each job queues
# the next piece with afterany on itself; a piece that finds encoder_final.pth exits at once. Preemption requeues
# the same job id, which resumes from latest.pth (saved every 200 steps, ~20 min).
set -euo pipefail
LABEL=$1; shift
[[ "$LABEL" =~ ^[A-Za-z0-9_]+$ ]] || { echo "label must be letters, digits, _: $LABEL"; exit 1; }
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
SAC_SSAMBA=${SAC_SSAMBA:-$HOME/sac-ssamba}
source "${SAC_SSAMBA}/env.sh"
export SAC_SSAMBA_SRC=${SAC_SSAMBA}/src
TAR=${PRETRAIN_TAR:-${SARSSL_DATA_DIR:-/scratch200/yotams2/SAC-SAR-SSL/data}/MicSig/simu_pretrain.tar}  # PRETRAIN_TAR: RealMAN pilot 12-09 (inherited by chained pieces)
EXP=${SARSSL_EXP_ROOT:-/scratch200/yotams2/SAC-SAR-SSL/exp}/ssamba_pretrain/${LABEL}
[ -f "$TAR" ] || { echo "no $TAR: run scripts/stage_simu_pretrain.sbatch first"; exit 1; }
mkdir -p "$EXP"
if [ -f "$EXP/encoder_final.pth" ]; then echo "$(date) $LABEL already finished"; exit 0; fi

# queue the next 12-h piece once per job id (a requeued job keeps its id and must not queue a second one)
if [ -n "${SLURM_JOB_ID:-}" ] && [ -z "${NO_CHAIN:-}" ] && [ ! -f "$EXP/.chained_${SLURM_JOB_ID}" ]; then
	next=$(sbatch --parsable --job-name="${SLURM_JOB_NAME:-ssamba_spat_pre}" ${EXCLUDE:+--exclude=$EXCLUDE} --dependency=afterany:${SLURM_JOB_ID} --chdir="$REPO_ROOT" \
		"$REPO_ROOT/scripts/ssamba_spatial_pretrain.sbatch" "$LABEL" "$@")
	echo "$next" > "$EXP/.chained_${SLURM_JOB_ID}"
	echo "next piece: $next"
fi

echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1): $LABEL $*"
echo "git $(git -C "$REPO_ROOT" rev-parse --short HEAD)$(git -C "$REPO_ROOT" diff --quiet || echo -dirty)"
cd "$REPO_ROOT/code"
rc=0
"$PYTHON" -u ssamba_spatial_pretrain.py --tar "$TAR" --exp-dir "$EXP" --num-workers 5 "$@" || rc=$?
echo "$(date) exit $rc"
if [ "$rc" -eq 0 ] && [ -f "$EXP/encoder_final.pth" ]; then touch "$EXP/.done"; fi  # for pretrain_gate.sbatch (11-30)
# loss guard fired (12-11): put it at the top of ~/STATUS.md
if [ "$rc" -ne 0 ] && [ -f "$EXP/GUARD_FIRED.json" ]; then
	sed -i "1a **!! LOSS GUARD FIRED $(date '+%F %H:%M'): $LABEL (job ${SLURM_JOB_ID:-local}) stopped; see $EXP/GUARD_FIRED.json**" "$HOME/STATUS.md" || true
	# STOP_WITH (12-12, clipped pair): cancel the partner run(s) too (job names = labels; chained pieces keep the name)
	for P in ${STOP_WITH:-}; do
		scancel -u "$USER" --name="$P" && sed -i "1a **!! STOPPED $P too (partner of $LABEL, loss guard; pre-registered stop condition)**" "$HOME/STATUS.md" || true
		scancel -u "$USER" --name="gate_$P" || true
	done
fi
# A crash (Python exits on its own with an error) stops the chain, so a bug can't loop through 12-h pieces.
# Time limit and preemption kill the job before this line runs, so they keep the next piece.
if [ "$rc" -ne 0 ] && [ -n "${SLURM_JOB_ID:-}" ] && [ -s "$EXP/.chained_${SLURM_JOB_ID}" ]; then
	scancel "$(cat "$EXP/.chained_${SLURM_JOB_ID}")" && echo "crash: cancelled next piece $(cat "$EXP/.chained_${SLURM_JOB_ID}")"
fi
exit $rc
