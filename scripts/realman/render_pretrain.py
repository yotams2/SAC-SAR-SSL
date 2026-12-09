"""RealMAN pilot Step 1 data (decisions 2026-12-09 08:08): build the pretraining tar for ipd16_{nosac,sac,sac_sim2rm}_rm,
in the layout ssamba_spatial_pretrain.py's TarMicSigDataset reads (members pretrain/<i>.wav, preval/<i>.wav; 4.112 s,
2 ch = mic 9 / mic 13 (12 cm), 16 kHz, PCM_16).

speech  : static utterances >= 4.112 s from the staged shards (stage_scene.py): pretrain = official TRAIN split
          (train_<scene>.tar, 21 scenes, none of the 8 test scenes); preval = official VAL split (val_<scene>.tar,
          13 scenes, none of the test scenes). One random 4.112-s crop per clip; utterance drawn with probability
          proportional to its number of valid start samples (= uniform over all valid crops).
noise   : RealMAN's own multichannel noise (train/ma_noise, 9 train scenes; same mics 9 / 13), any scene (only 9 of the
          24 train scenes have noise recordings). Each noise file is cut in time: first 90 % -> pretrain crops,
          last 10 % -> preval crops. Random 4.112-s crop, file drawn proportional to its usable length.
SNR     : U(15, 30) dB, as our simulated set. Reference = the REVERBERANT recorded speech (2-ch mean power); the sim
          set uses the direct-path signal, which real recordings do not provide -> planned deviation (decisions 08:08).
level   : the noisy mixture is scaled to RMS -25 dBFS (2-ch mean), then down to peak 0.99 if needed (int16).
          The trainer normalises each STFT by its mean magnitude, so the level only matters for quantisation.
meta    : <out>.meta.jsonl (per clip: split, i, stem, scene, start, noise stem / scene / start, snr_db, gain).
usage   : python render_pretrain.py SHARD_DIR NOISE_DIR OUT_TAR [N_TRAIN 50000] [N_VAL 4000] [SEED 20261209]
"""
import io
import json
import os
import sys
import tarfile

import numpy as np
import soundfile as sf

FS = 16000
NS = 65792  # 4.112 s at 16 kHz, = the trainer's clip length (T_SEC 4.112)
TEST = {'BadmintonCourt2', 'BasketballCourt1', 'Car-Gasoline', 'Classroom3', 'Library', 'LivingRoom5', 'OfficeRoom2',
        'UndergroundParking2'}
# Noise = ONLY these 9 train scenes (Yotam 12-09 ~08:25: training-scene noise only). Of the 26 train/ma_noise archives,
# excluded: the 3 held-out test scenes (BasketballCourt1, Car-Gasoline, UndergroundParking2) and the 14 noise-only scenes
# (BarberShop, Cafeteria2, ConstructionPlant, Laundry, LivingRoom9, Park, PedestrianStreet, Roadside1, Roadside2,
# ShoppingMall, Subway-Electric, SunkenPlaza2, Terrace1, Terrace2: no speech, not in our train-scene set -> left out).
NOISE_SCENES = {'BadmintonCourt1', 'Bus-Electric', 'Cafeteria1', 'Car-Electric', 'Classroom1', 'Gym', 'Market', 'OfficeLobby',
                'OfficeRoom3'}


def read_tar(path):
    """-> {stem: int16 (n, 2)} (kept as int16: 30 h speech + 41 h noise = 16 GB) and the meta rows."""
    out, meta = {}, None
    with tarfile.open(path) as tf:
        for m in tf:
            b = tf.extractfile(m).read()
            if m.name == 'meta.jsonl':
                meta = [json.loads(l) for l in b.decode().splitlines() if l.strip()]
            else:
                x, sr = sf.read(io.BytesIO(b), dtype='int16')
                assert sr == FS and x.ndim == 2 and x.shape[1] == 2, (path, m.name, sr, x.shape)
                out[m.name[:-4]] = x
    return out, meta


def load_speech(shard_dir, split):
    utts = []
    for fn in sorted(os.listdir(shard_dir)):
        if not (fn.startswith(split + '_') and fn.endswith('.tar')):
            continue
        scene = fn[len(split) + 1:-4]
        assert scene not in TEST, f'{fn}: test scene in {split}'
        wavs, meta = read_tar(os.path.join(shard_dir, fn))
        for m in meta:
            x = wavs[m['stem']]
            utts.append(dict(stem=m['stem'], scene=scene, x=x, dur=len(x) / FS))
    return utts


def load_noise(noise_dir):
    tr, va = [], []
    for fn in sorted(os.listdir(noise_dir)):
        if not fn.endswith('.tar'):
            continue
        scene = fn[:-4]
        assert scene in NOISE_SCENES and scene not in TEST, f'{fn}: not an allowed training-scene noise'
        wavs, _ = read_tar(os.path.join(noise_dir, fn))
        for stem, x in wavs.items():
            cut = int(0.9 * len(x))
            tr.append(dict(stem=stem, scene=scene, x=x[:cut], off=0))
            va.append(dict(stem=stem, scene=scene, x=x[cut:], off=cut))
    return tr, va


def pick(rng, items, key_len):
    w = np.array([max(key_len(u), 0) for u in items], float)
    return items[rng.choice(len(items), p=w / w.sum())]


def render(rng, utts, noises, n, split, tf, mf, stats):
    for i in range(n):
        u = pick(rng, utts, lambda u: len(u['x']) - NS + 1)
        s0 = int(rng.integers(0, len(u['x']) - NS + 1))
        s = u['x'][s0:s0 + NS] / 32768.0
        z = pick(rng, noises, lambda z: len(z['x']) - NS + 1)
        n0 = int(rng.integers(0, len(z['x']) - NS + 1))
        v = z['x'][n0:n0 + NS] / 32768.0
        snr = float(rng.uniform(15.0, 30.0))
        ps, pv = np.mean(s ** 2), np.mean(v ** 2)
        if ps <= 0 or pv <= 0:
            stats['zero_power'] += 1
        y = s + v * np.sqrt(ps / max(pv, 1e-20) / 10 ** (snr / 10))
        g = 10 ** (-25 / 20) / np.sqrt(np.mean(y ** 2) + 1e-20)
        g = min(g, 0.99 / (np.abs(y).max() + 1e-20))
        q = np.clip(np.round(y * g * 32767.0), -32768, 32767).astype(np.int16)
        b = io.BytesIO()
        sf.write(b, q, FS, subtype='PCM_16', format='WAV')
        d = b.getvalue()
        ti = tarfile.TarInfo(f'{split}/{i}.wav')
        ti.size = len(d)
        tf.addfile(ti, io.BytesIO(d))
        mf.write(json.dumps(dict(split=split, i=i, stem=u['stem'], scene=u['scene'], start=s0, noise=z['stem'],
                                 noise_scene=z['scene'], noise_start=z['off'] + n0, snr_db=round(snr, 3),
                                 gain=float(g))) + '\n')
        stats[split + '_scenes'][u['scene']] = stats[split + '_scenes'].get(u['scene'], 0) + 1
        nu = stats.setdefault(split + '_noise_used', {})
        nu[z['scene']] = nu.get(z['scene'], 0) + 1


def main(shard_dir, noise_dir, out_tar, n_train=50000, n_val=4000, seed=20261209):
    n_train, n_val, seed = int(n_train), int(n_val), int(seed)
    rng = np.random.default_rng(seed)
    ntr, nva = load_noise(noise_dir)
    got = sorted({z['scene'] for z in ntr})
    assert set(got) == NOISE_SCENES, f'noise scenes {got} != {sorted(NOISE_SCENES)}'
    stats = dict(seed=seed, n_train=n_train, n_val=n_val, zero_power=0, pretrain_scenes={}, preval_scenes={},
                 noise_files=len(ntr), noise_scenes=got, noise_h_train=sum(len(z['x']) for z in ntr) / FS / 3600,
                 noise_h_val=sum(len(z['x']) for z in nva) / FS / 3600)
    os.makedirs(os.path.dirname(out_tar), exist_ok=True)
    with tarfile.open(out_tar + '.part', 'w') as tf, open(out_tar + '.meta.jsonl', 'w') as mf:
        for split, src, noises, n in (('pretrain', 'train', ntr, n_train), ('preval', 'val', nva, n_val)):
            utts = load_speech(shard_dir, src)
            keep = [u for u in utts if len(u['x']) >= NS]
            stats[f'{split}_utts_all'], stats[f'{split}_h_all'] = len(utts), sum(u['dur'] for u in utts) / 3600
            stats[f'{split}_utts_kept'], stats[f'{split}_h_kept'] = len(keep), sum(u['dur'] for u in keep) / 3600
            print(f'[render] {split}: {len(keep)} / {len(utts)} static utterances >= 4.112 s, '
                  f'{stats[split + "_h_kept"]:.2f} / {stats[split + "_h_all"]:.2f} h', flush=True)
            render(rng, keep, noises, n, split, tf, mf, stats)
            stats[split + '_noise_scenes_used'] = sorted(stats.setdefault(split + '_noise_used', {}))
            del utts, keep
    os.replace(out_tar + '.part', out_tar)
    stats['tar_gb'] = os.path.getsize(out_tar) / 1e9
    json.dump(stats, open(out_tar + '.stats.json', 'w'), indent=1)
    print('[render]', json.dumps(stats), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:7])
