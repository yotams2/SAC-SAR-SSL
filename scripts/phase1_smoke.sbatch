#!/bin/bash
#SBATCH --job-name=phase1_smoke
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=0:40:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Phase 1 dry run (Yotam 11-28): code/_phase1_check.py (flags-off equivalence with the pre-edit trainer, P3 / P2 load and
# shapes), then 40 training steps each of P2 (clip target x1, gradient shares every 10 steps) and P3 on 2560 targets.
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source ~/sac-ssamba/env.sh
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src
X=/scratch200/yotams2/SAC-SAR-SSL/exp; A=$X/v1b_sigma_tau_A1
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
cd "$REPO_ROOT/code"
$PYTHON -u _phase1_check.py
BASE=(--tar /scratch200/yotams2/SAC-SAR-SSL/data/MicSig/simu_paired_pretrain_v2.tar --num-train 2560 --num-val 256 --log-every 10 --num-workers 5
	--lr-schedule cosine --warmup-frac 0.05 --grad-clip-median-mult 3 --grad-share-every 10
	--v1-rir-dir $X/rir_encoder/a1_design1 --tsac-spat-cue cosine --tsac-lambda-spec 0.1 --tsac-lambda-spat 0.1
	--tsac-pca-spec $A/pca/pca_spec.npz --tsac-pca-spat $A/pca/pca_spat.npz
	--tsac-sigma-spec 0.7564633275546291 --tsac-sigma-spat 0.5722367659350217 --tsac-temp-spec 0.6 --tsac-temp-spat 0.7
	--snapshot-epochs --own-scale 0 --max-steps 40)
for P in p2 p3; do
	E=$X/joint_pretrain/_smoke_phase1_$P; rm -rf $E
	F=(--clip-target-lambda 1 --clip-target-variant ${P2_VARIANT:-v4}); [ $P = p3 ] && F=(--dec-spat-bandpool)
	$PYTHON -u _swap_pretrain_v1.py "${BASE[@]}" --exp-dir $E "${F[@]}" 2>&1 | grep -E '^\[|"gs_|"val"|Error|Traceback|error' | cut -c1-1500
	ls $E
done
echo "$(date) done"
