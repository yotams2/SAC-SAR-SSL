#!/bin/bash
#SBATCH --job-name=archive_v2
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --constraint=ib_dj
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=8:00:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# D / A2 (Yotam 12-02 21:25): ARCHIVE, don't delete: the paired v2 set + its RIRs (~14.7 GB) from /scratch200 to
# /moshe-data: copy -> verify sha256 (source and copy) -> only then remove from /scratch200. Nothing else is touched.
set -euo pipefail
SRC=/scratch200/yotams2/SAC-SAR-SSL/data/MicSig
DST=/moshe-data/blaufer-data/yotams2/SAC-SAR-SSL/data/MicSig/archive_2026-12-02
FILES=(simu_paired_pretrain_v2.tar simu_paired_pretrain_v2.tar.index.json simu_paired_pretrain_v2.tar.meta.npz
       simu_paired_pretrain_v2.tar.nfiles simu_paired_pretrain_v2.tar.rirs.npz simu_paired_pretrain_v2.tar.rirs_pad60.npz)
echo "$(date) $(hostname) job $SLURM_JOB_ID"
[ -d /moshe-data/blaufer-data/yotams2 ] || { echo "no /moshe-data on this node"; exit 1; }
mkdir -p "$DST"
for f in "${FILES[@]}"; do [ -f "$SRC/$f" ] || { echo "missing $SRC/$f"; exit 1; }; done
cd "$SRC"; sha256sum "${FILES[@]}" > "$DST/SHA256SUMS.source"; echo "$(date) source sums done"; cat "$DST/SHA256SUMS.source"
for f in "${FILES[@]}"; do cp -p "$SRC/$f" "$DST/$f.part" && mv "$DST/$f.part" "$DST/$f"; done
echo "$(date) copy done"; du -sh "$DST"
cd "$DST"; sha256sum -c SHA256SUMS.source   # exits non-zero (set -e) on any mismatch: nothing is removed
cp SHA256SUMS.source SHA256SUMS
mkdir -p ~/exp-records/archive; cp SHA256SUMS ~/exp-records/archive/simu_paired_pretrain_v2.SHA256SUMS
for f in "${FILES[@]}"; do rm -v "$SRC/$f"; done
echo "$(date) ARCHIVED to $DST (verified); removed from $SRC"
quota -s -f /scratch200 || true
