#!/bin/bash
#SBATCH --job-name=sacshuf_dry
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,282,283,284,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# B2 dry run (Yotam 12-02 21:25): 1. replay ipd16_sac (today's code, no shuffle), 20 steps: step-20 losses vs its log;
# 2. ipd16_sacshuf launch args, 40 steps (computes the full 50k train cue table + 512 val); 3. checks: args diff
# (sacshuf vs replay: only sac_shuffle_seed; replay vs ipd16_sac: recorded keys equal), table == online cues,
# table == B1 table, permutation saved, effective neighbours of the shuffled targets vs unshuffled (B1).
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$HOME/sac-ssamba/env.sh"
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src
X=/scratch200/yotams2/SAC-SAR-SSL
TAR=$X/data/MicSig/simu_pretrain.tar
REF=$X/exp/ssamba_pretrain/ipd16_sac
OUT=$X/exp/_smoke_sacshuf
rm -rf "$OUT"; mkdir -p "$OUT"
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "git $(git -C "$REPO_ROOT" rev-parse --short HEAD)$(git -C "$REPO_ROOT" diff --quiet || echo -dirty)"
cd "$REPO_ROOT/code"
SMOKE=(--num-val 512 --num-workers 5)
echo "===== replay ipd16_sac, 20 steps"
"$PYTHON" -u ssamba_spatial_pretrain.py --tar "$TAR" --exp-dir "$OUT/replay" --sac-lambda 0.02 --max-steps 20 "${SMOKE[@]}"
echo "===== ipd16_sacshuf launch args, 40 steps"
"$PYTHON" -u ssamba_spatial_pretrain.py --tar "$TAR" --exp-dir "$OUT/shuf" --sac-lambda 0.02 --sac-shuffle-seed 20261202 --max-steps 40 "${SMOKE[@]}"
echo "===== args diff"
"$PYTHON" -u _args_diff.py "$OUT/shuf/args.json" "$OUT/replay/args.json" --allow sac_shuffle_seed
"$PYTHON" - "$REF" "$OUT" <<'PY'
import json, sys
R, P = json.load(open(sys.argv[1] + '/args.json')), json.load(open(sys.argv[2] + '/replay/args.json'))
local = {'exp_dir', 'max_steps', 'num_val'}
d = {k: (R[k], P.get(k, '<absent>')) for k in R if k not in local and R[k] != P.get(k)}
print('[diff] replay vs ipd16_sac, keys recorded in ipd16_sac:', d or 'none')
print('[diff] keys added since ipd16_sac (replay = trainer defaults):', {k: P[k] for k in P if k not in R})
PY
echo "===== step-20 losses: replay vs ipd16_sac log, and shuf"
for f in "$REF/log.jsonl" "$OUT/replay/log.jsonl" "$OUT/shuf/log.jsonl"; do grep -m1 '"step": 20,' "$f" | cut -c1-260; done
echo "===== table checks"
"$PYTHON" -u ../scripts/diag/sacshuf_check.py "$TAR" "$OUT/shuf"
echo "$(date) done"
