#!/bin/bash
#SBATCH --job-name=bmld
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --qos=public
#SBATCH --gres=gpu:1
#SBATCH --exclude=compute-0-[18,53,58,300,376,419,420]
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --nice=100
#SBATCH --open-mode=append
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# BMLD benchmark (arXiv 2606.14820; Yotam 12-07 14:55): eval only, frozen encoders, stimuli generated on the fly.
# usage: sbatch bmld.sbatch [--smoke]; MODELS="m1 m2" sbatch ... runs only those (no stats)   (smoke: 500 Hz, 2 SNRs, 4 trials per model)
# gramt_bt needs labhamlet/gramt-binaural-time in the HF cache (446 MB; fetched once by fetch_gramt_bt.sh, online).
set -euo pipefail
source ~/sac-ssamba/env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
P=/scratch200/yotams2/venvs/sac/bin/python; S=~/SAC-SAR-SSL/scripts/external_benchmarks
echo "$(date) $(hostname) job $SLURM_JOB_ID args $*"
for m in ${MODELS:-gramt_bt gramt_bf ipd16_nosac ipd16_sac ipd16_nosac_2x ipd16_sac_2x ipd16_random}; do
	[ -z "${1:-}" ] && [ -f /scratch200/yotams2/SAC-SAR-SSL/exp/external_benchmarks/bmld/bmld_trials_$m.npz ] && continue
	$P -u $S/bmld.py --model $m "$@"
done
[ -z "${1:-}" ] && [ -z "${MODELS:-}" ] && $P -u $S/bmld_stats.py
echo "$(date) done"
