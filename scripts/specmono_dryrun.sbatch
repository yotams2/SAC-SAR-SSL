#!/bin/bash
#SBATCH --job-name=specmono_dry
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out

# Dry run (2026-12-01, RQ3) for the 10-ep spectral-only run with the mono-matching front end (stage2_pretrain.py
# --spec-only): front-end checks (_stage2_check.py, spectral part runs before the spatial part), then 40 steps of the
# exact launch config. Exp dir exp/_smoke_specmono (deleted after reading). Usage: sbatch scripts/specmono_dryrun.sbatch
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$HOME/sac-ssamba/env.sh"
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src
TAR=/scratch200/yotams2/SAC-SAR-SSL/data/MicSig/simu_pretrain.tar
OUT=/scratch200/yotams2/SAC-SAR-SSL/exp/_smoke_specmono
rm -rf "$OUT"; mkdir -p "$OUT"
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "git $(git -C "$REPO_ROOT" rev-parse --short HEAD)$(git -C "$REPO_ROOT" diff --quiet || echo -dirty)"
cd "$REPO_ROOT/code"
echo "===== front-end + (refactored) stage-2 path checks"
"$PYTHON" -u _stage2_check.py --tar "$TAR" --spat-ckpt /scratch200/yotams2/SAC-SAR-SSL/exp/ssamba_pretrain/ipd16_sac/encoder_final.pth
echo "===== spec-only launch config, 40 steps"
"$PYTHON" -u stage2_pretrain.py --tar "$TAR" --exp-dir "$OUT/s" --spec-only --own-scale 1 --nepoch 10 --seed 1 \
	--snapshot-epochs --num-val 512 --log-every 10 --max-steps 40 --num-workers 5
"$PYTHON" - "$OUT/s/args.json" <<'PY'
import json, sys
a = json.load(open(sys.argv[1]))
pa = json.load(open('/scratch200/yotams2/SAC-SAR-SSL/exp/joint_pretrain/pilotA_spec/args.json'))
print('[diff vs pilotA_spec args]')
for k in sorted(set(a) | set(pa)):
	if a.get(k, '<absent>') != pa.get(k, '<absent>'):
		print(f'  {k}: pilotA={pa.get(k, "<absent>")}  new={a.get(k, "<absent>")}')
PY
ls -la "$OUT/s"
echo "$(date) done"
