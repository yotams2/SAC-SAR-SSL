"""MRSSpeech Step 0a (Yotam 12-08 23:15; decisions 23:17): select STATIC-tagged segments >= 4 s from the 410 per-session
metadata.json files (MRSAudio/MRSAudio, MRSSpeech/dramaNNN/metadata.json) and fix the splits.

Splits (fixed 12-08): test = room (scene) 5, speakers that appear ONLY in room 5 (10 speakers);
room5_excl = room-5 segments of speakers also seen in rooms 6 / 7 (staged for the label check only, never in the pilot);
train / val = rooms 6 + 7, val = a seeded ~5 % of the room-6+7 sessions (whole sessions; seed 20261208).
STATIC = spatial_prompt starts with "[STATIC" (case-insensitive; 11 untagged segments are dropped).
Stdlib only (runs on the Jupyter node).

usage: python -I select_segments.py META_DIR OUT_DIR
writes OUT_DIR/segments.tsv (one row per selected segment), OUT_DIR/splits/{train,val,test,room5_excl}_sessions.txt,
OUT_DIR/splits/test_speakers.txt, OUT_DIR/select_summary.txt
"""
import collections
import json
import os
import random
import sys

MIN_DUR = 4.0
SEED = 20261208
VAL_FRAC = 0.05
TEST_ROOM = 5


def main(meta_dir, out_dir):
    os.makedirs(os.path.join(out_dir, 'splits'), exist_ok=True)
    segs, spk_rooms, sess_room = [], collections.defaultdict(set), {}
    for fn in sorted(os.listdir(meta_dir)):
        sess = fn[:-5]
        for s in json.load(open(os.path.join(meta_dir, fn))):
            room = s['scene']
            spk_rooms[s['speaker_name']].add(room)
            sess_room[sess] = room
            tag = s['spatial_prompt'].strip().strip('"').upper()
            if not tag.startswith('[STATIC'):
                continue
            dur = s['stop'] - s['start']
            if dur < MIN_DUR:
                continue
            segs.append(dict(session=sess, item=s['item_name'], room=room, speaker=s['speaker_name'], tag='STATIC',
                             start=s['start'], stop=s['stop'], dur=round(dur, 3), wav_fn=s['wav_fn'], pos_fn=s['pos_fn'],
                             ear_pos=s['ear_pos']))
    test_spk = sorted(sp for sp, r in spk_rooms.items() if r == {TEST_ROOM})
    tv_sess = sorted(se for se, r in sess_room.items() if r != TEST_ROOM)
    rng = random.Random(SEED)
    val_sess = set(rng.sample(tv_sess, round(VAL_FRAC * len(tv_sess))))
    for g in segs:
        if g['room'] == TEST_ROOM:
            g['split'] = 'test' if g['speaker'] in test_spk else 'room5_excl'
        else:
            g['split'] = 'val' if g['session'] in val_sess else 'train'
    cols = ['session', 'item', 'room', 'speaker', 'split', 'tag', 'start', 'stop', 'dur', 'wav_fn', 'pos_fn', 'ear_pos']
    with open(os.path.join(out_dir, 'segments.tsv'), 'w') as f:
        f.write('\t'.join(cols) + '\n')
        for g in segs:
            f.write('\t'.join(json.dumps(g[c]) if c == 'ear_pos' else str(g[c]) for c in cols) + '\n')
    by = collections.defaultdict(set)
    for g in segs:
        by[g['split']].add(g['session'])
    for sp, ss in by.items():
        open(os.path.join(out_dir, 'splits', f'{sp}_sessions.txt'), 'w').write('\n'.join(sorted(ss)) + '\n')
    open(os.path.join(out_dir, 'splits', 'test_speakers.txt'), 'w').write('\n'.join(test_spk) + '\n')
    lines = [f'selected {len(segs)} STATIC segments >= {MIN_DUR} s, {sum(g["dur"] for g in segs) / 3600:.2f} h, '
             f'{len({g["session"] for g in segs})} sessions; est. 16 kHz int16 stereo '
             f'{sum(g["dur"] for g in segs) * 64000 / 1e9:.1f} GB']
    for sp in ('train', 'val', 'test', 'room5_excl'):
        gs = [g for g in segs if g['split'] == sp]
        lines.append(f'{sp:10s} segs {len(gs):6d}  h {sum(g["dur"] for g in gs) / 3600:6.2f}  sessions {len(by[sp]):4d}  '
                     f'speakers {len({g["speaker"] for g in gs}):3d}  rooms {sorted({g["room"] for g in gs})}')
    lines.append(f'val sessions = {len(val_sess)} / {len(tv_sess)} room-6+7 sessions (seed {SEED}); '
                 f'test speakers ({len(test_spk)}): {" ".join(test_spk)}')
    vs = {g['speaker'] for g in segs if g['split'] == 'val'}
    ts = {g['speaker'] for g in segs if g['split'] == 'train'}
    lines.append(f'val speakers also in train: {len(vs & ts)} / {len(vs)} (val = held-out sessions, not speakers); '
                 f'test speakers in train/val: {len(set(test_spk) & (vs | ts))}')
    open(os.path.join(out_dir, 'select_summary.txt'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
