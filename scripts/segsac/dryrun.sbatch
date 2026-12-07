#!/bin/bash
#SBATCH --job-name=segsac_dry
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,282,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# segSAC Phase 1 dry run (Yotam 12-07 11:15; decisions c248295). 1. lambda rule on the init model (20 batches,
# r = |grad segSAC| / |grad CE| on model.spec) -> exp/segsac/seg_sac_rule.json; 2. 120 steps at lambda(r = 1), DTW cue
# (args: SEG_DIST, default dtw); 3. config diff vs specobj_c2 (only seg_* keys); 4. summary -> exp/segsac/dryrun_<dist>.json
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$HOME/sac-ssamba/env.sh"
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src
DIST=${1:-dtw}
X=/scratch200/yotams2/SAC-SAR-SSL; OUT=$X/exp/_dry_segsac_$DIST; S=$X/exp/segsac
rm -rf "$OUT"; mkdir -p $S
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "git $(git -C "$REPO_ROOT" rev-parse --short HEAD)$(git -C "$REPO_ROOT" diff --quiet || echo -dirty)"
source "$REPO_ROOT/scripts/specobj_args.sh"
cd "$REPO_ROOT/code"
echo "===== 1. lambda rule ($DIST)"
"$PYTHON" -u spec_objective_pretrain.py --tar $X/data/MicSig/simu_pretrain.tar --exp-dir "$OUT/rule" "${ARGS_SEGSAC[@]}" --seg-dist $DIST --seg-sac-rule-batches 20
cp "$OUT/rule/seg_sac_rule.json" $S/seg_sac_rule_$DIST.json
LAM=$("$PYTHON" -c "import json;print(json.load(open('$S/seg_sac_rule_$DIST.json'))['lambda_for_share']['1.0'])")
echo "===== 2. 120 steps at lambda(r=1) $LAM"
"$PYTHON" -u spec_objective_pretrain.py --tar $X/data/MicSig/simu_pretrain.tar --exp-dir "$OUT/run" "${ARGS_SEGSAC[@]}" --seg-dist $DIST --seg-sac-lambda "$LAM" --max-steps 120 --num-val 512 --log-every 10
echo "===== 3. config diff vs specobj_c2"
"$PYTHON" -u _args_diff.py "$OUT/run/args.json" "$X/exp/joint_pretrain/specobj_c2/args.json" --allow "$ALLOW_SEGSAC" --absent-default "$ABSENT_SEGSAC"
cp "$OUT/run/log.jsonl" $S/dry_log_$DIST.jsonl
echo "===== 4. summary"
"$PYTHON" - "$S" "$DIST" <<'PY'
import json, sys, numpy as np
S, dist = sys.argv[1:3]
L = [json.loads(l) for l in open(f'{S}/dry_log_{dist}.jsonl')]
tr = [r for r in L if 's_per_step' in r]; va = [r for r in L if 'val' in r]
st = tr[1:]  # drop the first window (warm-up / kernel compilation)
c = json.load(open(f'{S}/seg_sac_rule_{dist}.json'))
f = lambda k: float(np.mean([r[k] for r in st]))
res = {'dist': dist, 'steps': tr[-1]['step'], 'lambda_r1': c['lambda_for_share']['1.0'], 'r_median': c['r_median'],
       'lambda_for_share': c['lambda_for_share'], 's_per_step': f('s_per_step'), 'cue_s_per_step': f('seg_cue_ms') / 1000,
       'cue_fraction': f('seg_cue_ms') / 1000 / f('s_per_step'), 'eff_pre': f('seg_eff_pre'), 'eff_post': f('seg_eff_post'),
       'same_mass_pre': f('seg_same_mass_pre'), 'same_mass_pre_p90': f('seg_same_mass_pre_p90'), 'same_mass_post_max': max(r['seg_same_mass_post'] for r in tr),
       'kept_frac': f('seg_kept_frac'), 'S': f('seg_S'), 'logS1': f('seg_logS1'),
       'seg_sac_first_last': [tr[0]['seg_sac'], tr[-1]['seg_sac']], 'ce_first_last': [tr[0]['ce'], tr[-1]['ce']],
       'grad_norm_first_last': [tr[0]['grad_norm'], tr[-1]['grad_norm']], 'grad_norm_max': max(r['grad_norm_max'] for r in tr),
       'grad_clip_frac': f('grad_clip_frac'), 'max_mem_gb': tr[0].get('max_mem_gb'), 'val': va[-1]['val'] if va else None,
       'rule_batches': [{k: b[k] for k in ('r', 'g_ce', 'g_seg', 'seg_sac', 'ce')} for b in c['batches']]}
res['DTW_OVER_HALF_STEP'] = bool(res['cue_fraction'] > 0.5)
res['PASS'] = bool(res['same_mass_post_max'] < 1e-6 and np.isfinite(res['seg_sac_first_last']).all() and res['steps'] >= 100)
json.dump(res, open(f'{S}/dryrun_{dist}.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != 'rule_batches'}, indent=1))
PY
rm -rf "$OUT"
echo "$(date) DRY RUN DONE"
