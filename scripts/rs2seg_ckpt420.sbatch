#!/bin/bash
#SBATCH --job-name=rs2seg_ck420
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,282,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Yotam 2026-12-02 13:55 §2: re-run the rs2seg dry run's step 3 (launch config, 420 steps = 300 warm-up + 120) with the
# checkpoint KEPT (the dry run deleted it), from the committed code c4c3b00 (git archive snapshot). No training launch.
# Check: the step-20..420 train log must match the dry run 23878799's (2 %).
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$HOME/sac-ssamba/env.sh"
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src
X=/scratch200/yotams2/SAC-SAR-SSL; TAR=$X/data/MicSig/simu_pretrain.tar
OUT=$X/exp/_rs2seg_step420; REF=$X/exp/_smoke_rs2seg/smoke
rm -rf "$OUT"; mkdir -p "$OUT"
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
source "$REPO_ROOT/scripts/rs2seg_args.sh"
LAM_SEG=$(python3 -c "import json;print(json.load(open('$RS2SEG_RULE'))['seg_lambda'])")
cd $X/exp/_code_snap_c4c3b00/code
"$PYTHON" -u ssamba_spatial_pretrain.py --tar "$TAR" --exp-dir "$OUT" "${RS2SEG_ARGS[@]}" --seg-lambda "$LAM_SEG" --max-steps 420 --log-every 20 --num-val 512 --num-workers 5
"$PYTHON" - "$REF/log.jsonl" "$OUT/log.jsonl" <<'PY'
import json, sys
rd = lambda f: {r['step']: r for r in map(json.loads, open(f)) if 'mpg' in r}
a, b = rd(sys.argv[1]), rd(sys.argv[2])
worst = max(abs(b[s][k] - a[s][k]) / max(abs(a[s][k]), 1e-3) for s in a for k in ('mpg', 'mpc', 'sac', 'cka_L5', 'cka_L13', 'cka_seg'))
print(f'[match] max rel diff vs dry run over {len(a)} log points: {worst:.2%}')
PY
rm -f "$OUT/latest.pth"
ls -la "$OUT"
echo "$(date) done"
