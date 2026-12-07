#!/bin/bash
#SBATCH --job-name=archive_ls2x
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --constraint=ib_dj
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=8:00:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# segSAC Phase 2B disk (Yotam 12-07 12:08): ARCHIVE, do not delete: the LibriSpeech 2x half tar (~13.2 GB; the 2x runs are done) from /scratch200 to
# /moshe-data: copy -> verify sha256 (source and copy) -> only then remove from /scratch200. Nothing else is touched.
set -euo pipefail
SRC=/scratch200/yotams2/SAC-SAR-SSL/data/MicSig
DST=/moshe-data/blaufer-data/yotams2/SAC-SAR-SSL/data/MicSig/archive_2026-12-07
FILES=(simu_ls2x_pretrain.tar simu_ls2x_pretrain.tar.index.json simu_ls2x_pretrain.tar.meta.npz simu_ls2x_pretrain.tar.nfiles)
echo "$(date) $(hostname) job $SLURM_JOB_ID"
[ -d /moshe-data/blaufer-data/yotams2 ] || { echo "no /moshe-data on this node"; exit 1; }
mkdir -p "$DST"
for f in "${FILES[@]}"; do [ -f "$SRC/$f" ] || { echo "missing $SRC/$f"; exit 1; }; done
cd "$SRC"; sha256sum "${FILES[@]}" > "$DST/SHA256SUMS.source"; echo "$(date) source sums done"; cat "$DST/SHA256SUMS.source"
for f in "${FILES[@]}"; do cp -p "$SRC/$f" "$DST/$f.part" && mv "$DST/$f.part" "$DST/$f"; done
echo "$(date) copy done"; du -sh "$DST"
cd "$DST"; sha256sum -c SHA256SUMS.source   # exits non-zero (set -e) on any mismatch: nothing is removed
cp SHA256SUMS.source SHA256SUMS
mkdir -p ~/exp-records/archive; cp SHA256SUMS ~/exp-records/archive/simu_ls2x_pretrain.SHA256SUMS
for f in "${FILES[@]}"; do rm -v "$SRC/$f"; done
echo "$(date) ARCHIVED to $DST (verified); removed from $SRC"
quota -s -f /scratch200 || true
