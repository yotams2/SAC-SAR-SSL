#!/bin/bash
# Pre-authorised disk relief (Yotam 12-07 15:55; results decisions): ONLY if the 60 GB guard would block the segSAC_sc2
# launch (or a Phase 2 eval), ARCHIVE (not delete) v1_teacher_amba_s1.npy and simu_paired_dry.tar (+ their sidecar files)
# from /scratch200 to /moshe-data: copy -> verify sha256 -> only then remove. Needs a node that mounts /moshe-data.
# Idempotent: already-archived files (absent from SRC, present + verified in DST) are skipped.
set -euo pipefail
SRC=/scratch200/yotams2/SAC-SAR-SSL/data/MicSig
DST=/moshe-data/blaufer-data/yotams2/SAC-SAR-SSL/data/MicSig/archive_2026-12-07b
FILES=(v1_teacher_amba_s1.npy v1_teacher_amba_s1.json v1_teacher_amba_s1.stats.npz
       simu_paired_dry.tar simu_paired_dry.tar.done simu_paired_dry.tar.index.json)
[ -d /moshe-data/blaufer-data/yotams2 ] || { echo "[archive_free] no /moshe-data on $(hostname)"; exit 1; }
todo=(); for f in "${FILES[@]}"; do [ -f "$SRC/$f" ] && todo+=("$f"); done
[ ${#todo[@]} -gt 0 ] || { echo "[archive_free] nothing left to archive (all already in $DST)"; exit 0; }
mkdir -p "$DST"; cd "$SRC"
sha256sum "${todo[@]}" > "$DST/SHA256SUMS.source.$$"; cat "$DST/SHA256SUMS.source.$$"
for f in "${todo[@]}"; do cp -p "$SRC/$f" "$DST/$f.part" && mv "$DST/$f.part" "$DST/$f"; done
cd "$DST"; sha256sum -c "SHA256SUMS.source.$$"   # set -e: any mismatch -> nothing removed
cat "SHA256SUMS.source.$$" >> SHA256SUMS; rm "SHA256SUMS.source.$$"
mkdir -p ~/exp-records/archive; cp SHA256SUMS ~/exp-records/archive/archive_2026-12-07b.SHA256SUMS
for f in "${todo[@]}"; do rm -v "$SRC/$f"; done
echo "[archive_free] $(date) ARCHIVED ${todo[*]} to $DST (verified); removed from $SRC"
