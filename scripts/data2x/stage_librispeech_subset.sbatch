#!/bin/bash
#SBATCH --job-name=stage_ls_sub
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --constraint=ib_dj
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=6:00:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# 2x data track (Yotam 12-02 21:25, A1 + D): stage ONLY a speaker-balanced LibriSpeech train-clean-100 subset
# (hours = WSJ0 tr, the 1x source; seed 20,000,000) from the moshe archive into one tar on /scratch200, for the GPU
# render (gen_simu_paired.py --src_ext flac). Also: probe-disjointness grep (no probe manifest names LibriSpeech).
set -euo pipefail
LSTAR=/moshe-data/blaufer-data/yotams2/data/LibriSpeech.tar
WSJ=/moshe-data/blaufer-data/yotams2/SAC-SAR-SSL/data/SrcSig/wsj0/tr   # read in place (the scratch tar is gone)
D=/scratch200/yotams2/SAC-SAR-SSL/data
OUT=$D/SrcSig_librispeech_tc100_sub.tar
SEED=20000000
echo "$(date) $(hostname) job $SLURM_JOB_ID"
[ -f "$LSTAR" ] || { echo "no $LSTAR"; exit 1; }
[ ! -e "$OUT" ] || { echo "$OUT exists: refusing"; exit 1; }
L=${TMPDIR:-/tmp}/ls_$SLURM_JOB_ID; mkdir -p $L/w $L/l; trap 'rm -rf $L' EXIT
df -h $L | tail -1; ls -la $LSTAR
P=$( (tar -tf $LSTAR || true) | awk '/train-clean-100\//{sub(/train-clean-100\/.*/, "train-clean-100"); print; exit}')
[ -n "$P" ] || { echo "no train-clean-100 in $LSTAR"; exit 1; }; echo "member prefix: $P"
tar -xf $LSTAR -C $L/l "$P"; echo "$(date) LS extracted: $(find $L/l -name '*.flac' | wc -l) flac"
[ -d "$WSJ" ] || { echo "no $WSJ"; exit 1; }; echo "WSJ0 tr: $(find $WSJ -name '*.wav' | wc -l) wav"
source ~/sac-ssamba/env.sh
"$PYTHON" -u ~/SAC-SAR-SSL/scripts/data2x/select_librispeech.py $WSJ "$L/l/$P" $D/librispeech_tc100_sub $SEED
cut -f4 $D/librispeech_tc100_sub.tsv | tail -n +2 | sed 's|^|tc100/|' > $L/list
ln -s "$L/l/$P" $L/tc100
tar -chf $OUT.part -C $L -T $L/list && mv $OUT.part $OUT
echo "$(date) wrote $OUT: $(tar -tf $OUT | wc -l) files, $(du -h $OUT | cut -f1)"
echo "== probe disjointness: probe manifests / lists naming LibriSpeech (expect none)"
find /scratch200/yotams2/sac-ssamba/data -maxdepth 3 -type f \( -name '*.json' -o -name '*.csv' -o -name '*.tsv' \) \
  ! -name 'librispeech_*' -size -200M -print0 | xargs -0 grep -l -i "librispeech" | head || true
echo "(librispeech_*.json = the mono SAC pretraining manifests, not probes; spatial probes = WSJ0 tr/dt/et, gen_simu_certain_room)"
echo "$(date) done"; quota -s -f /scratch200 || true
