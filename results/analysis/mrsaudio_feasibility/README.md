# "SAC from the wild": MRSAudio / MRSSpeech feasibility (2026-12-08)

Question (Yotam, 12-08 ~20:20; decisions.md 20:25): can we pretrain on real binaural recordings (MRSSpeech) and evaluate
localisation on real data? FEASIBILITY ONLY: no GPU, no training, no bulk download.
Downloaded: ≈ 0.5 GB in total (all 410 metadata.json, 0.26 GB; 8,372 trajectory .npy from 30 seeded sessions, 40 MB;
27 sample wavs, ≈ 55 MB; train.csv; 100 MB speed test sent to /dev/null). Kept in /scratch200/yotams2/mrsaudio_feas (355 MB, deletable).
Scripts in this folder (stdlib only, run on the Jupyter node): hflist, meta_stats, movement, pick_static, itd, split, npyread.

## Verdict: CONDITIONAL GO for a pilot (pretraining data: GO; real-data evaluation: GO but weak, n = 1 test room)

## 1. Access and licence
- Hosted on Hugging Face, public, **not gated**, no request needed: `MRSAudio/MRSAudio` (org repo, updated 2026-08-29, per-session
  folders `MRSSpeech/dramaNNN/`) and `verstar/MRSAudio` (older author repo, folders named after Chinese film scripts). Use the org repo.
- Licence: **CC BY-NC-SA 4.0** (paper §3, GitHub MRSAudio_Main/dataset_license.md: NC, ShareAlike, users indemnify the authors,
  cite the paper). The HF cards say cc-by-sa-4.0 (org) / cc-by-4.0 (verstar); follow the most restrictive one (BY-NC-SA).
  Research use OK; our resampled copy is a derivative (NC-SA, don't redistribute outside the group); checkpoints trained on it: NC to be safe.
- Reachable from the cluster (Jupyter node): one 100 MB file at **23 MB/s**. Anonymous rate limit **3,000 file resolves / 5 min**:
  the 244,598 wav+npy files need ≥ 6.8 h on request count alone (wav only ≥ 3.4 h); an HF token raises the limit.

## 2. Format
- MRSSpeech folder = binaural only (no FOA: FOA exists only in MRSLife / MRSSound). Per segment: `segmentNNN.wav` (**stereo, 48 kHz,
  32-bit float**), `segmentNNN.npy` (trajectory), plus a per-session `metadata.json` and `dramaNNN.mp4` (video, 92 GB total, not needed).
- Receiver: a 3Dio Free Space XLR binaural mic (paper A.1); dummy head vs worn is not stated, but **the receiver is static**: one fixed
  `ear_pos` (x, y, z, yaw, pitch, roll) per room, identical across all sessions of that room (0 / 410 sessions vary). No head turning.
- Segments are consecutive single-talker turns (start / stop in the session); duration p5/25/50/75/95 = 1.0 / 1.9 / 3.3 / 6.2 / 16.7 s
  (max 95 s); 134 h in segments ≥ 4 s, 72 h ≥ 10 s. Mandarin scripted drama dialogue (scripts, phone alignments in metadata).
- HF holds **177.4 h** (122,299 segments, 410 sessions), not the 206 h stated in the paper.

## 3. Labels
- Trajectory npy: float64 (T, 5) = x, y, z [m], t [ms from session start], UWB tag id; **20 Hz** (50 ms); one tag per segment (the talker);
  covers ≥ 90 % of the segment.
- Frame: **listener-relative and already rotated to the head**: the data_process code "centralizes the log according to the ear position";
  ITD sign check on 17 static segments: x = listener's right, (y = front, z = up re ears) in all three rooms despite room yaws −90° / 0°
  → 13–14 / 17 agree; 3–4 disagree (scene-5 ITD ≈ 0 at az −129°, two scene-6/7 cases with the wrong sign). ⇒ **label check needed**
  (see pilot step 0). The textual `spatial_prompt` often contradicts the coordinates; ignore it.
- Derivable: head-relative azimuth, elevation, distance per 50 ms ✓. Geometric TDOA: **missing the ear / mic spacing** and head model
  (3Dio Free Space geometry not given) → use a free-field or Woodworth model with an effective spacing fitted on train-room static segments
  (observed |ITD| up to ≈ 650 µs, i.e. ≈ head-sized+), or use lateral angle / azimuth directly as targets. No RIRs, T60, DRR or room
  dimensions given (only scene id + listener / camera position), so no reverb probes.
- Geometry is narrow: distance p5–p95 0.7–3.5 m, elevation 2–37° (standing talkers, seated-height receiver at 0.95–0.99 m).
  Positions span full 360° azimuth.

## 4. Movement (30 seeded sessions, 10 per room, 8,372 segments; movement_stats.txt)
| windows (within a segment) | n | az range p50 / 75 / 90 / 95 (°) | frac < 5° | dist range p50 / 95 (m) |
|---|---|---|---|---|
| STATIC-tagged, 4 s | 3,846 | 0.1 / 1.2 / 3.9 / 7.1 | 0.92 | 0.0 / 0.1 |
| STATIC-tagged, 10 s | 808 | 0.3 / 2.5 / 6.2 / 10.8 | 0.87 | 0.0 / 0.2 |
| DYNAMIC-tagged, 4 s | 3,486 | 25.8 / 40.9 / 60.6 / 73.2 | 0.06 | 0.5 / 1.3 |
| DYNAMIC-tagged, 10 s | 703 | 63.6 / 89.2 / 119.4 / 144.0 | 0.02 | 1.0 / 2.0 |
| all, 4 s | 7,332 | 4.2 / 24.9 / 45.2 / 59.8 | 0.51 | 0.1 / 1.1 |

Half the data (89.6 h DYNAMIC) moves a lot: talkers walk ≈ 1.4 m per 4 s. The metadata STATIC tag is reliable (92 % of 4-s windows < 5°),
so clip-level SAC can run on STATIC segments as-is; the listener never moves.

## 5. Rooms and speakers
- **3 rooms only** (scene 5 / 6 / 7: 33.8 / 61.3 / 82.4 h; 83 / 132 / 195 sessions; 26 / 19 / 28 speakers), each with ONE listener position.
- 44 speakers (paper / page say 44 / 50); 14 appear in all three rooms.
- Held-out speakers AND room: **hold out room 5 + its 10 room-5-only speakers** → test 11.3 h (STATIC ≥ 4 s: 6.2 h ≈ 5,500 4-s clips);
  train = rooms 6 + 7, 143.6 h (STATIC ≥ 4 s 48.1 h); 22.5 h discarded (room-5 talkers also seen in training). Room 6 / 7 hold-outs are
  smaller (3.4 / 22.2 h, 0.8 / 6.3 h static). Caveat: an unseen room = one room + one listener spot (n = 1, no CI over rooms).

## 6. Size and disk
- Raw MRSSpeech wav: **244.8 GB** (48 kHz f32 stereo); npy 0.53 GB; json 0.26 GB; mp4 92.2 GB (skip).
- At 16 kHz stereo int16: **40.8 GB** total; rooms 6+7 (train) ≈ 33 GB; STATIC ≥ 4 s only ≈ 14.8 GB (train 11.1 GB, test room 1.4 GB).
- Staging (fits: 139 GB free, 60 GB guard → 79 GB usable): CPU job(s), per session: download its wavs + npy to node-local /tmp
  (≤ 2.2 GB per session) → resample 48k f32 → 16k int16 (soxr / torchaudio) → append to a tar shard on /scratch200 → delete raw.
  Raw never touches /scratch200. ≈ 3–7 h (rate limit / 23 MB/s), several jobs in parallel by session range if a token is used.
  Recommended: everything at 16 kHz (41 GB), or STATIC ≥ 4 s + test room only (≈ 15 GB) if disk is tight.

## 7. Published localisation on MRSSpeech
- **None.** The paper's SELD benchmark (Table 6) is on MRSSound (STARSS23-style, FOA / binaural, ConvNet / Transformer, ER20° 0.99–1.17,
  F20° 5.9–13.0, LECD 35.7–48.8°, LRCD 41–87), not speech; no split files published for MRSSpeech. Paper tasks on MRSSpeech = spatial TTS
  (ANG / DIS cosine) and spatialisation. Nothing to compare to: we define our own protocol (fine for the thesis; no external number).

## Draft pilot plan (NOT launched; needs Yotam's go)
0. **Staging + label check (CPU only, ~0.5 day):** stage at 16 kHz (above). Label sanity: on ≈ 2,000 STATIC ≥ 4 s segments from rooms
   6 + 7, GCC-PHAT ITD vs sin(lateral angle); fit effective spacing; report sign agreement and R². Pass = sign agreement ≥ 90 % for
   |lateral| > 30°; if fail, investigate (tag ↔ talker mismatch, time offset) before any GPU.
1. **Pretraining (2 arms, 1 seed):** ipd16_nosac_mrs and ipd16_sac_mrs, the ipd16 recipe unchanged except data = MRSSpeech rooms 6 + 7,
   4.112-s random crops, **steps matched to 1× ipd16**. SAC cues (5-cue SAC, z-normed on MRS train stats) computed on the crop.
   Primary: SAC only on STATIC-tagged crops (48 h); moving crops still train the base objective. Variant if needed:
   segment-level TDOA cue = GCC-PHAT per 0.5-s frame, SAC on cue trajectories (reuse segSAC machinery) — only after go.
2. **Real-data eval (frozen, nice 100):** test = room 5, room-5-only speakers, STATIC ≥ 4 s, 4-s clips; probe trained on STATIC clips from
   rooms 6 + 7 (dev = 3 held-out train-room speakers). Targets: lateral angle (MAE °), azimuth (sin / cos, MAE ° and front-back confusion),
   elevation, distance (MAE m), geometric TDOA (fitted spacing). Encoders: ipd16_{nosac,sac}_mrs, ipd16_sac_2x and ipd16_nosac_2x
   (sim-pretrained), PinnaNet, GRAM-T binaural-frame, random-init ipd16, GCC-PHAT / SAC-5 hand-feature row.
   Pre-register before launching: SAC helps on real data = paired-bootstrap CI of lateral-angle MAE difference (nosac − sac) > 0;
   sim → real gap = ipd16_sac_2x vs ipd16_sac_mrs.
3. **Cost:** staging 0 GPU-h (CPU ≈ 6–10 h); pretraining ≈ 12–15 GPU-h per arm at 1×-matched steps (ipd16_sacshuf / 2× runs hit the 12-h
   limit on RTX 6000 Ada), so ≈ 25–30 GPU-h; evals ≈ 2–3 GPU-h (8 encoders × ~5,500 + train clips, PinnaNet / GRAM-T slowest);
   total ≈ 30–35 GPU-h. Disk: 15–41 GB data + ≈ 2 × 3 GB checkpoints + < 5 GB embeddings → ≤ 50 GB, inside the guard.

## Risks
- Only 3 rooms / 3 listener spots: "held-out room" generalisation is anecdotal; the sim probes stay the main room-generalisation evidence.
- Label noise (3–4 / 17 ITD disagreements) — step 0 decides.
- No reverb labels: real-data eval is localisation only (no T60 / DRR / C50).
- Mandarin read drama vs our English sim speech: irrelevant for localisation, relevant if speech probes are added later.
- Close sources (median 1.2–1.9 m, near field) and one receiver height: narrower than the sim distribution.
