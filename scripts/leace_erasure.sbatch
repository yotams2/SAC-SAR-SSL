#!/bin/bash
#SBATCH --job-name=leace_erasure
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,282,283,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Yotam 2026-12-02 16:00 §2: post-hoc LEACE erasure of WavLM (L13 + L5 top-32 PCs, segment columns) from FROZEN ipd16_sac
# and the random-init control (code/leace_fit.py); then the §2 R² diagnostic on both erased encoders, and submits (nice 100)
# their speech probe (+ ipd16_sac reference in the same job) and frozen spatial evals (TDOA T60 DRR / C50 ABS, lineareval).
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$HOME/sac-ssamba/env.sh"
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src HF_HUB_OFFLINE=1
P=/scratch200/yotams2/SAC-SAR-SSL/exp/ssamba_pretrain; S=$P/ipd16_sac/encoder_final.pth
A=$P/leace_ipd16_sac/encoder_final.pth; B=$P/leace_random_ipd16/encoder_final.pth
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) git $(git -C "$REPO_ROOT" rev-parse --short HEAD)"
cd "$REPO_ROOT/code"
[ -f "$A" ] || "$PYTHON" -u leace_fit.py --src "$S" --out "$A"
[ -f "$B" ] || "$PYTHON" -u leace_fit.py --src "random:$S" --out "$B"
"$PYTHON" -u r2_wavlm_diag.py --out /scratch200/yotams2/SAC-SAR-SSL/exp/_r2diag/r2diag_2026-12-02.jsonl --ckpt leace_ipd16_sac="$A" --ckpt leace_random_ipd16="$B"
cd "$REPO_ROOT"
for pair in "leace_ipd16_sac $A" "leace_random_ipd16 $B"; do set -- $pair
	for tasks in "TDOA T60 DRR" "C50 ABS"; do
		CLEAN_FROZEN_CKPT=1 EVAL_TASKS="$tasks" EXTRA_ARGS="--ssamba-input ipd" sbatch --parsable --nice=100 \
			--job-name=${1}_$(echo $tasks | tr ' ' '_') scripts/ssamba_spatial_snapshot_eval.sbatch "$2" "$1" lineareval
	done
done
(cd ~/sac-ssamba && sbatch --parsable --nice=100 --job-name=leace_probe scripts/ipd16_probe.sbatch \
	/scratch200/yotams2/sac-ssamba/exp/_probes/leace_probe_2026-12-02.jsonl "--tasks sc2,sid,iemocap" "$A" "$B" "$S")
echo "$(date) done"
