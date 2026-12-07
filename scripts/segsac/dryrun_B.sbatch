#!/bin/bash
#SBATCH --job-name=segsac_dryB
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,282,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# segSAC Phase 2B dry run (Yotam 12-07 11:15 / 12:08; decisions c248295, 824dafc). ARM = c2 | seg | clip.
#  c2  : 120 steps on the SC2 tar + config diff vs specobj_c2 (only the SC2-data keys)
#  seg : lambda rule (20 batches, r = |grad segSAC| / |grad CE|; lambda(r = 1) = 1 / median r) -> 120 steps -> diff vs specobj_c2 (+ seg_*)
#  clip: lambda_c rule (C4's: 0.5 / median r) -> 120 steps -> diff vs specobj_c4p (only SC2-data keys, clip_cues_dir, clip_sac_lambda)
# -> exp/segsac/dryB_<arm>.json (+ rules exp/segsac/{seg_sac_rule_sc2,clip_sac_rule_sc2}.json)
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$HOME/sac-ssamba/env.sh"
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src
ARM=$1
X=/scratch200/yotams2/SAC-SAR-SSL; OUT=$X/exp/_dry_segsacB_$ARM; S=$X/exp/segsac
rm -rf "$OUT"; mkdir -p $S
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) ARM $ARM"
echo "git $(git -C "$REPO_ROOT" rev-parse --short HEAD)$(git -C "$REPO_ROOT" diff --quiet || echo -dirty)"
source "$REPO_ROOT/scripts/specobj_args.sh"
cd "$REPO_ROOT/code"
TR="--tar $SC2TAR"
case $ARM in
c2) A=("${ARGS_C2SC2[@]}"); EXTRA=(); REF=specobj_c2; ALLOW=$ALLOW_SC2DATA,max_steps;;
seg) A=("${ARGS_SEGSC2[@]}")
	"$PYTHON" -u spec_objective_pretrain.py $TR --exp-dir "$OUT/rule" "${A[@]}" --seg-sac-rule-batches 20
	cp "$OUT/rule/seg_sac_rule.json" $S/seg_sac_rule_sc2.json
	LAM=$("$PYTHON" -c "import json;print(json.load(open('$S/seg_sac_rule_sc2.json'))['lambda_for_share']['1.0'])")
	EXTRA=(--seg-sac-lambda $LAM); REF=specobj_c2; ALLOW=$ALLOW_SC2DATA,$ALLOW_SEGSAC;;
clip) A=("${ARGS_CLIPSC2[@]}")
	"$PYTHON" -u spec_objective_pretrain.py $TR --exp-dir "$OUT/rule" "${A[@]}" --clip-sac-rule-batches 20
	cp "$OUT/rule/clip_sac_rule.json" $S/clip_sac_rule_sc2.json
	LAM=$("$PYTHON" -c "import json;print(json.load(open('$S/clip_sac_rule_sc2.json'))['lambda'])")
	EXTRA=(--clip-sac-lambda $LAM); REF=specobj_c4p; ALLOW=$ALLOW_SC2DATA,clip_cues_dir,clip_sac_lambda;;
*) echo "ARM c2|seg|clip"; exit 1;;
esac
echo "===== 120 steps ${EXTRA[*]}"
"$PYTHON" -u spec_objective_pretrain.py $TR --exp-dir "$OUT/run" "${A[@]}" "${EXTRA[@]}" --max-steps 120 --num-val 512 --log-every 10
echo "===== config diff vs $REF"
"$PYTHON" -u _args_diff.py "$OUT/run/args.json" "$X/exp/joint_pretrain/$REF/args.json" --allow "$ALLOW" --absent-default "$ABSENT_SC2"
cp "$OUT/run/log.jsonl" $S/dryB_log_$ARM.jsonl
"$PYTHON" - "$S" "$ARM" <<'PY'
import json, sys, numpy as np
S, arm = sys.argv[1:3]
L = [json.loads(l) for l in open(f'{S}/dryB_log_{arm}.jsonl')]
tr = [r for r in L if 's_per_step' in r]; va = [r for r in L if 'val' in r]
st = tr[1:]
f = lambda k: float(np.mean([r[k] for r in st])) if k in st[0] else None
res = {'arm': arm, 'steps': tr[-1]['step'], 's_per_step': f('s_per_step'), 'ce_first_last': [tr[0]['ce'], tr[-1]['ce']],
       'frame_acc_last': tr[-1]['frame_acc'], 'grad_norm_max': max(r['grad_norm_max'] for r in tr), 'max_mem_gb': tr[0].get('max_mem_gb'),
       'val': va[-1]['val'] if va else None}
for k in ('seg_sac', 'clip_sac'):
    if k in tr[0]: res[k + '_first_last'] = [tr[0][k], tr[-1][k]]
for k in ('seg_cue_ms', 'seg_eff_pre', 'seg_eff_post', 'seg_same_mass_pre', 'seg_kept_frac', 'seg_S', 'seg_logS1', 'clip_eff_nb'):
    if k in st[0]: res[k] = f(k)
if 'seg_same_mass_post' in tr[0]: res['seg_same_mass_post_max'] = max(r['seg_same_mass_post'] for r in tr)
if 'seg_cue_ms' in res: res['cue_fraction'] = res['seg_cue_ms'] / 1000 / res['s_per_step']
res['PASS'] = bool(res['steps'] >= 100 and np.isfinite(res['ce_first_last']).all() and res.get('seg_same_mass_post_max', 0) < 1e-6
                   and res.get('cue_fraction', 0) <= 0.5)
json.dump(res, open(f'{S}/dryB_{arm}.json', 'w'), indent=1); print(json.dumps(res, indent=1))
PY
rm -rf "$OUT"
echo "$(date) DRY RUN DONE"
