#!/bin/bash
#SBATCH --job-name=render_2x
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,282,283,284,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=8:00:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# 2x data (Yotam 12-02 21:25 / 23:09): 50,000 1x-style clips (k 1, 4.112 s, crop before conv, diffuse white noise SNR
# 15-30, 0.9 peak) from the LibriSpeech subset matched to 1x (data/librispeech_tc100_2x.tsv, nested in the staged tar),
# seed 20,000,000 (scenes 2e7+idx, utterances 2.1e7+u, noise 2.2e7+clip). Test (8 scenes) first, then the full set,
# then render_check.py (draws == coverage simulation). Output data/MicSig/simu_ls2x_pretrain.tar (+ .meta.npz, .nfiles).
set -euo pipefail
D=/a/home/cc/students/enginer/yotams2/SAC-SAR-SSL/code/data_generation
X=/scratch200/yotams2/SAC-SAR-SSL/data
OUT=$X/MicSig/simu_ls2x_pretrain.tar
TSV=$X/librispeech_tc100_2x.tsv
ARGS=(--src_ext flac --split pretrain --n_scenes 50000 --k 1 --seed 20000000 --clip_sec 4.112 --workers 6)
[ ! -e "$OUT" ] || { echo "$OUT exists: refusing"; exit 1; }
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
source ~/SAC-SAR-SSL/scripts/space_guard.sh; space_guard
L=${TMPDIR:-/tmp}/ls2x_$SLURM_JOB_ID; mkdir -p $L; trap 'rm -rf $L' EXIT
tail -n +2 $TSV | cut -f2 | sed 's|^|tc100/|' > $L/list
tar -xf $X/SrcSig_librispeech_tc100_sub.tar -C $L -T $L/list
echo "unpacked $(find $L/tc100 -name '*.flac' | wc -l) flac (list $(wc -l < $L/list))"
source ~/sac-ssamba/env.sh
module load CUDA/CUDA-12.2 2>/dev/null || true
export PYTHONPATH=/scratch200/yotams2/venvs/gpurir_shim${PYTHONPATH:+:$PYTHONPATH}
cd $D
T=$L/test.tar
$PYTHON -u gen_simu_paired.py --src_dir $L/tc100 --out_tar $T "${ARGS[@]}" --last_scene 8
$PYTHON - <<PY
import io, tarfile, numpy as np, soundfile
m = np.load('$T.meta.npz', allow_pickle=True)
with tarfile.open('$T') as tf:
    for mem in tf.getmembers()[:8]:
        x, fs = soundfile.read(io.BytesIO(tf.extractfile(mem).read()))
        assert fs == 16000 and x.shape == (int(4.112 * 16000), 2), (mem.name, x.shape)
        assert mem.name.startswith('pretrain/'), mem.name
print('[test] 8 clips of', x.shape, '; k', int(m['k']), '; spk', m['spk'][:3], '; T60_edc', np.round(m['T60_edc'], 2))
PY
$PYTHON -u gen_simu_paired.py --src_dir $L/tc100 --out_tar $OUT.part "${ARGS[@]}"
mv $OUT.part.meta.npz $OUT.meta.npz; mv $OUT.part.nfiles $OUT.nfiles; mv $OUT.part $OUT
$PYTHON -u ~/SAC-SAR-SSL/scripts/data2x/render_check.py $OUT $L/tc100 $TSV
(cd ~/SAC-SAR-SSL/code && $PYTHON -c "import ssamba_spatial_pretrain as P; i = P.tar_index('$OUT'); print('[index]', len(i), 'wav')")  # built once, before two trainers read it
ls -la $OUT*; quota -s -f /scratch200 || true; echo "$(date) done"
