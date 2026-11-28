#!/bin/bash
# Phase 1 pilots (Yotam 11-28): one change each on V1b-A′-noanc 10 ep (pilotc_v1bA_noanc_l01: swap 10, spectral + spatial
# teacher SAC λ0.1, own_scale 0, paired v2, new recipe, seed 1).
#   P2: --clip-target-lambda <W>  the swap target also at clip resolution (16 bands x ILD / cos IPD / sin IPD / IC)
#   P3: --dec-spat-bandpool       the decoder sees 16 per-band time-mean spatial tokens
# Before submitting, the command is parsed with the trainer's own argparse and compared with the reference args.json:
# any difference other than the pilot's flag (and exp_dir / tar / num_workers / snapshot_epochs, as for the reference's
# own launch) stops the launch.
# Usage, from the SAC-SAR-SSL root: bash scripts/launch_phase1.sh P2 <W> <v4|v2|v3> | P3   [--hold]   (DRY=1: check + print only)
set -euo pipefail
source scripts/space_guard.sh
[ -n "${DRY:-}" ] || space_guard
P=$1; shift
X=/scratch200/yotams2/SAC-SAR-SSL/exp; A=$X/v1b_sigma_tau_A1; REF=$X/joint_pretrain/pilotc_v1bA_noanc_l01
export PAIRED_TAR=/scratch200/yotams2/SAC-SAR-SSL/data/MicSig/simu_paired_pretrain_v2.tar
export TRAINER=_swap_pretrain_v1.py
export EXCLUDE='compute-0-[18,53,58,291,300,376,419,420]'  # forwarded to chained pieces
BASE=(--lr-schedule cosine --warmup-frac 0.05 --grad-clip-median-mult 3 --grad-share-every 500
	--v1-rir-dir $X/rir_encoder/a1_design1 --tsac-spat-cue cosine --tsac-lambda-spec 0.1 --tsac-lambda-spat 0.1
	--tsac-pca-spec $A/pca/pca_spec.npz --tsac-pca-spat $A/pca/pca_spat.npz
	--tsac-sigma-spec 0.7564633275546291 --tsac-sigma-spat 0.5722367659350217 --tsac-temp-spec 0.6 --tsac-temp-spat 0.7
	--snapshot-epochs --own-scale 0)
case $P in
	P2) W=$1; V=$2; shift 2; run=pilotc_p2${V}_w${W//./}; L=jointcp2${V}w${W//./}
		ARGS=("${BASE[@]}" --clip-target-lambda "$W" --clip-target-variant "$V")
		want="{'clip_target_lambda'}"; [ "$V" != v4 ] && want="{'clip_target_lambda', 'clip_target_variant'}";;
	P3) run=pilotc_p3_bandpool; L=jointcp3bandpool; ARGS=("${BASE[@]}" --dec-spat-bandpool); want="{'dec_spat_bandpool'}";;
	*) echo "P2 <W> <variant> or P3"; exit 1;;
esac
python3 - "$REF/args.json" code/$TRAINER "$PAIRED_TAR" "$want" "${ARGS[@]}" <<'PY'
import argparse, ast, json, sys, textwrap
ref, src, tar, want, argv = json.load(open(sys.argv[1])), open(sys.argv[2]).read(), sys.argv[3], ast.literal_eval(sys.argv[4]), sys.argv[5:]
i = src.rindex('\n', 0, src.index('ap = argparse.ArgumentParser()')) + 1
block = textwrap.dedent(src[i:src.index('args = ap.parse_args()')].expandtabs(4))
ns = {'argparse': argparse}; exec(block, ns)
new = vars(ns['ap'].parse_args(['--tar', tar, '--exp-dir', 'x'] + argv))
skip = {'exp_dir', 'num_workers', 'snapshot_epochs'}
diff = {k: (ref.get(k, '<absent>'), new.get(k)) for k in set(ref) | set(new) if k not in skip and ref.get(k) != new.get(k)}
added_default = {k for k, (r, n) in diff.items() if r == '<absent>' and n in (0.0, False, 'v4') and k not in want}  # new flags at their off default
diff = {k: v for k, v in diff.items() if k not in added_default}
print(f"[check] vs pilotc_v1bA_noanc_l01/args.json: differences {diff}; new flags at their off default {sorted(added_default)}")
sys.exit(0 if set(diff) == want else 1)
PY
if [ -n "${DRY:-}" ]; then
	echo "$run (evals $L): TRAINER=$TRAINER EXCLUDE=$EXCLUDE sbatch ${1:-} --exclude=$EXCLUDE scripts/swap_pretrain.sbatch $run ${ARGS[*]}"; exit 0
fi
[ -e $X/joint_pretrain/$run ] && { echo "$run exists already: not relaunching"; exit 1; }
ev=scripts/evals/$run.sh
printf '#!/bin/bash\n# %s (Phase 1 %s, scripts/launch_phase1.sh): scripts/evals/phase1_pilot.sh (labels %s_*).\nRUN=%s L=%s exec bash scripts/evals/phase1_pilot.sh\n' $run $P $L $run $L > $ev
j=$(sbatch --parsable ${1:-} --exclude=$EXCLUDE scripts/swap_pretrain.sbatch $run "${ARGS[@]}")
gt=$(sbatch --parsable --dependency=afterany:$j scripts/pretrain_gate.sbatch $X/joint_pretrain/$run $j $ev)
echo "$run: piece $j, gate $gt, eval $ev"
