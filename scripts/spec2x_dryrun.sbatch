#!/bin/bash
#SBATCH --job-name=spec2x_dry
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,282,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Spectral 2x dry run (Yotam 12-03 12:45). Usage: sbatch spec2x_dryrun.sbatch <C2_2X|C4_2X>
#  1. prep report: k-means usage entropy 1x vs 2x; (C4) eGeMAPS-18 stats 1x -> 2x shifts + reproduction of the 1x stats
#  2. 1x spectral input stats REPRODUCED: 1 step of the 1x reference recipe on the 1x tar -> [stats] == the reference log's
#  3. 40 steps of the 2x arm: [stats] (2x, same procedure) -> 1x -> 2x shift; [sched] must be 781 / epoch, 3905 total,
#     warm-up 195 (1x: 390 / 3900 / 195; step-based cosine, no patience)
#  4. config diff vs the reference's args.json: only extra_tar, nepoch, labels_dir (C4: + clip_cues_dir) may differ
# Prints "[dry run] PASS" at the end only if every step passed.
set -euo pipefail
ARM=$1
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$HOME/sac-ssamba/env.sh"
export SAC_SSAMBA_SRC=$HOME/sac-ssamba/src
X=/scratch200/yotams2/SAC-SAR-SSL; OUT=$X/exp/_smoke_spec2x_${ARM}
rm -rf "$OUT"; mkdir -p "$OUT"
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "git $(git -C "$REPO_ROOT" rev-parse --short HEAD)$(git -C "$REPO_ROOT" diff --quiet || echo -dirty)"
source "$REPO_ROOT/scripts/specobj_args.sh"
eval "A=(\"\${ARGS_${ARM}[@]}\")"; eval "ALLOW=\${ALLOW_${ARM}}"; eval "ABSENT=\${ABSENT_${ARM}}"
if [ "$ARM" = C2_2X ]; then REF=specobj_c2; REFLOG=/scratch200/yotams2/logs/specobj_c2_23874770.out; A1=("${ARGS_C2[@]}"); CHK=kmeans
else REF=specobj_c4; REFLOG=/scratch200/yotams2/logs/specobj_c4_23877307.out; A1=("${ARGS_C4[@]}" --clip-sac-lambda 0.08741255380096725); CHK="kmeans eg18"; fi
cd "$REPO_ROOT/code"
echo "===== 1. prep report"
"$PYTHON" -u spec2x_checks.py $CHK
echo "===== 2. 1x input stats reproduced"
"$PYTHON" -u spec_objective_pretrain.py --tar $X/data/MicSig/simu_pretrain.tar --exp-dir "$OUT/rep1x" "${A1[@]}" --max-steps 1 --num-val 128 --num-workers 5 2>&1 | tee "$OUT/rep1x.log" | grep "\[stats\]\|\[sched\]\|\[data\]"
S1=$(grep "^\[stats\]" "$REFLOG" | head -1); R1=$(grep "^\[stats\]" "$OUT/rep1x.log" | head -1)
echo "  reference ($REF): $S1"; echo "  reproduced:        $R1"
[ "$S1" = "$R1" ] || { echo "[dry run] FAIL: 1x stats not reproduced"; exit 1; }
echo "===== 3. 2x arm, 40 steps"
"$PYTHON" -u spec_objective_pretrain.py --tar $X/data/MicSig/simu_pretrain.tar --exp-dir "$OUT/run" "${A[@]}" --max-steps 40 --num-val 512 --num-workers 5 --log-every 10 2>&1 | tee "$OUT/run.log" | grep -v "^\s*$" | tail -25
grep -q "^\[sched\] 781 steps / epoch, 3905 total, warm-up 195 steps" "$OUT/run.log" || { echo "[dry run] FAIL: schedule"; grep "\[sched\]" "$OUT/run.log"; exit 1; }
grep -q "^\[data\] train 100000, val 4000" "$OUT/run.log" || { echo "[dry run] FAIL: data size"; grep "\[data\]" "$OUT/run.log"; exit 1; }
R2=$(grep "^\[stats\]" "$OUT/run.log" | head -1)
python3 - "$S1" "$R2" <<'PY'
import re, sys
f = lambda s: [float(x) for x in re.findall(r'-?\d+\.\d+', s)]
(m1, s1), (m2, s2) = f(sys.argv[1]), f(sys.argv[2])
print(f'[stats] spectral fbank input 1x mean {m1:.4f} std {s1:.4f} -> 2x mean {m2:.4f} std {s2:.4f}: mean shift {(m2 - m1) / s1:+.3f} 1x std, std change {(s2 - s1) / s1:+.3f}')
PY
echo "[steps] 1x reference: $(grep '^\[sched\]' "$REFLOG" | head -1) | 2x: $(grep '^\[sched\]' "$OUT/run.log" | head -1) (+5 steps = +0.13 %: 100000 // 128 = 781 per epoch x 5)"
echo "===== 4. config diff vs $REF"
"$PYTHON" -u _args_diff.py "$OUT/run/args.json" "$X/exp/joint_pretrain/$REF/args.json" --allow "$ALLOW" --absent-default "$ABSENT"
rm -rf "$OUT/run" "$OUT/rep1x"
echo "$(date) [dry run] PASS"
