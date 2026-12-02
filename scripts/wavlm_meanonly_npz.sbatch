#!/bin/bash
#SBATCH --job-name=wavlm_meanonly
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# 2026-12-02: wavlm_resid_meanonly.npz = B with zero cue rows and intercept = the training-set mean (L5/L10/L13).
set -euo pipefail
source "$HOME/sac-ssamba/env.sh"
T=/scratch200/yotams2/SAC-SAR-SSL/exp/wavlm_targets
"$PYTHON" - "$T" <<'PY'
import sys, numpy as np
T = sys.argv[1]; d = np.load(f'{T}/wavlm_resid.npz'); out = {}
for k in (5, 10, 13):
    B = np.zeros_like(d[f'B_L{k}'])
    B[-1] = np.load(f'{T}/wavlm_pretrain_L{k}.npy', mmap_mode='r').astype(np.float64).mean(0)
    out[f'B_L{k}'] = B
    print(k, float(np.linalg.norm(B[-1])), float(np.linalg.norm(d[f'B_L{k}'][-1])))
np.savez(f'{T}/wavlm_resid_meanonly.npz', **out); print('ok')
PY
