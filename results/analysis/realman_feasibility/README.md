# RealMAN (+ LOCATA eval-only) feasibility (2026-12-09)

Question (Yotam 12-09 07:40; decisions 07:41): replace the paused MRSSpeech track with RealMAN (Yang et al. 2024,
arXiv 2406.19959) for "SAC from the wild"; LOCATA as an eval-only benchmark. FEASIBILITY ONLY: no GPU, no bulk download.
Downloaded: ≈ 1 GB in total (RealMAN metadata 31 MB kept in /scratch200/yotams2/realman_feas; one scene archive
train/ma_speech/LivingRoom2.rar, 0.95 GB, node-local, deleted after the check; LOCATA: zip directories + 3 small
files via HTTP range reads, < 5 MB). Scripts: SAC-SAR-SSL scripts/realman (sample_check.{py,sbatch}, rm_scenes.py,
httpzip.py). Job: realman_sample 24004607 (CPU).

## Verdict: GO for a pilot (RealMAN = pretraining + main real eval); LOCATA = small eval-only sanity set, no rule on it

## 1. Access, licence, size (RealMAN)
- Hugging Face `AISHELL/RealMAN`, public, **not gated**; also aishelltech.com/RealMAN; code github.com/Audio-WestlakeU/RealMAN.
- Licence **CC BY 4.0** (GitHub README; no NC / SA). Redistribution allowed with attribution.
- Download from the cluster: **62 MB/s** (0.95 GB in 15 s, anonymous, one file). One `.rar` per scene and subset;
  the cluster's `bsdtar` (libarchive 3.8.1, /powerapps/share/rocky9/mamba/miniforge3/bin) lists and extracts them
  (no extra tools needed).
- Total 811.8 GB: train 570.3 (ma_speech 191.2, ma_noise 373.8, dp_speech 11.3), val 29.5 + val_raw 71.3,
  test 42.2 + test_raw 98.3. Multichannel clean speech (`ma_speech`) = 191.2 + 26.9 + 40.0 ≈ **258 GB** (32 mono 48 kHz
  16-bit FLAC files per utterance, `<utt>_CH{0..31}.flac`).
- **2 channels at 16 kHz int16:** all speech 83.7 h → 19.3 GB; static only 48.3 h → 11.1 GB; pilot split (below)
  static train 30.1 h + val 4.4 h + test 4.2 h → **8.9 GB**; keeping the four 12-cm diameters (8 mics) → ≈ 36 GB.

## 2. Array geometry and pairs
- 32 mics (BP899 omni), array 1.40 m high. Geometry from the authors' code (`baselines/SSL/utils_.py`,
  `audiowu_high_array_geometry`): mic 0 centre; rings r = 3 / 6 / 9 cm with 8 mics each (mics 1–8, 9–16, 17–24;
  first mic of each ring on +x, counter-clockwise, 45° steps); 25 / 26 / 27 at x = −12 / +12 / +15 cm; 28–31 vertical
  (z = ±4.5, ±9 cm).
- 116 horizontal pairs with 10–15 cm spacing (pairs.txt). Closest to our 0.11–0.13 m: **12.0 cm** = the four
  diameters of the 6-cm ring, all centred on the array centre: **9–13 (axis 0°), 10–14 (45°), 11–15 (90°), 12–16 (135°)**;
  also 0–25, 0–26, 1–21, 1–27, 2–22 … (one-sided, 12 cm).
- Azimuth → TDOA (our convention, utils_simu_rir_sig: TDOA = (|s − m_b| − |s − m_a|)/c, > 0 when mic a is nearer):
  for pair (a, b) with axis angle α (a → b), far field TDOA = −(d/c) cos(el) cos(az − α); exact near-field value from
  (az, el, distance), all labelled. Broadside: our sim has no fixed array orientation (only the inter-mic axis matters),
  so any pair works; for **9–13** (α = 0°, ch0 = mic 9 at +x) the labelled half-plane az 0–180° maps one-to-one onto
  TDOA (no front-back fold); 11–15 / 10–14 / 12–16 fold the half-plane.
- **Convention check (24004607; LivingRoom2 train, 104 static clips, az 37–108°):** GCC-PHAT on the 4 diameters vs the
  geometric TDOA, fitted az_geo = s·az_label + offset: best **s = +1, offset +1°** (median |err| 15 µs ≈ ¼ sample at
  16 kHz; identity 17 µs) → labels are counter-clockwise from +x (mic 1 / 9 direction), as in the code. Per pair:
  9–13 median 9 µs, 95 % within one 16-kHz sample, sign 90 %; 12–16 8 µs, 99 %, sign 98 %; 10–14 15 µs, 86 %;
  **11–15 69 µs, 47 % — anomalous** (the paper's 5-ch "linear" array 11, 3, 0, 7, 12 is not collinear in the code's
  numbering either → possible hardware ↔ code channel mismatch on ring 2). One scene and a narrow az range only →
  a broader check (all train scenes, full az range) is pilot step 0; primary pair = 9–13.

## 3. Labels
- Fisheye camera above the array tracks an LED on the loudspeaker; azimuth / elevation from camera calibration, distance
  from height + elevation; automatic detection, manually double-checked (paper §3.4). **Temporal resolution 100 ms.**
  Static utterances carry one (az, el, distance); moving ones a per-100-ms list (CSV). No accuracy figure in the paper.
- 2024-10 update fixed the speaker azimuth and added el / distance; use the current CSVs (downloaded 12-09).
- Static 48.3 h / moving 35.6 h; static clip length p5 / 50 / 95 = 3.3 / 4.8 / 6.0 s (sample scene). Static azimuth
  covers 0–360° but deciles are 0, 31, 51, 71, 91, 111, 134, 159, 178, 195, 360: ~90 % in 0–195° (sources mostly in
  front of the array's +y half-plane). Elevation ~ −5 to 15°, distance ~0.5–5 m (paper App. B.4, unverified summary).
- Quality caveats: sources are a **loudspeaker playing** Mandarin speech (55 speakers, 27 m / 28 f, studio / living-room
  recordings), not live talkers; directivity not modelled; noise recorded separately (ma_noise) — clean ma_speech is
  what we would use.

## 4. Scenes and a held-out-scene split
32 speech scenes: 26 indoor, 2 outdoor (BasketballCourt1 / 2), 1 semi-outdoor (SunkenPlaza1), 3 transport (Bus-Electric,
Car-Electric, Car-Gasoline). Hours per scene and split: scenes.txt (from dataset_info/scene_info.json; T60 0.07–4.9 s).
Official split = speaker-disjoint (43 / 6 / 6) but scenes shared (40 / 17 / 21 scene-split pairs).
**Proposal (24 / 8 scenes, speakers disjoint via the official speaker split):**
- test scenes = BadmintonCourt2, OfficeRoom2, UndergroundParking2 (test-only scenes), BasketballCourt1 (outdoor),
  Car-Gasoline (transport), Library, Classroom3, LivingRoom5 (indoor; T60 0.07–4.93 s); test = official TEST-split
  utterances in these 8 scenes: **static 4.2 h** (moving 3.2 h).
- train = official TRAIN-split utterances in the other 24 scenes (20 indoor, 1 outdoor, 1 semi-outdoor, 2 transport):
  **static 30.1 h** (moving 23.1 h); dropped: train utterances in test scenes (static 6.8 h).
- val = official VAL-split utterances in train scenes: static 4.4 h (speakers disjoint from train and test).
- (official test split in train scenes, static 2.6 h: unused, or a "seen scene / unseen speaker" context row.)

## 5. Published localisation baselines on RealMAN (paper §4; official split, scenes shared, NOT our held-out split)
Azimuth only, 1° grid; MAE (°) and ACC (% frames with |err| < 5°), noisy speech (SNR ≈ 0 dB on test).
- CRNN, 9-ch (centre + 3-cm ring), Table 5 — train speech / noise: sim / sim static 60.4 % / 7.8°, moving 58.8 / 9.6;
  sim / real 52.4 / 22.9, 48.4 / 21.4; real / sim 80.0 / 5.7, 75.8 / 8.4; **real / real 89.2 / 2.2, moving 86.7 / 3.1**.
- IPDnet, Table 6: fixed array (5-ch line, per §4.3) static 87.0 / 3.0, moving 85.4 / 3.1; variable array (2–8 ch,
  mics 0–27) static 87.1 / 2.4, moving 78.8 / 3.7. No 2-ch-only number.
- Not comparable to a frozen 2-mic linear probe on held-out scenes (multi-channel, supervised, noisy, shared scenes);
  context only. A like-for-like anchor would be a supervised 2-ch row trained by us.

## 6. LOCATA (eval only)
- Official corpus: Zenodo record 3630471, **ODC-BY** (attribution); dev.zip 6.2 GB + eval.zip 13.1 GB (zip, deflate;
  27.1 + 57.4 GB uncompressed; wav 48 kHz **float64**). Ground-truth positions released for eval too.
  labhamlet/LOCATA on HF is an **empty repo** (README with licence tag only, 2026-01) — use Zenodo. Individual members
  can be range-read from the zips (no full download).
- Arrays: DICIT (15-ch planar), benchmark2 (12-ch robot head), Eigenmike (32-ch sphere), **dummy = 2 hearing aids
  on a dummy head, 4 ch**: mic 1–2 and 3–4 ≈ 0.9 cm apart (within an aid), **1–3 / 2–4 ≈ 15.7 cm across the head =
  binaural ear pair** (from position_array_dummy.txt) → fits PinnaNet / GRAM-T (binaural) and our 2-ch encoders
  (as a 15.7-cm pair with head shadow). Positions from optical tracking (~8 ms steps), array pose given per frame.
- Tasks: 1 single static source, static array; 2 multiple static; 3 single moving source; 4 multiple moving;
  5 / 6 = 3 / 4 with a moving array (dummy carried / head turning). Durations are tiny — dummy, all recordings:
  task 1 0.4 + 1.4 min (3 dev + 13 eval), task 3 1.2 + 1.9 min, task 5 3.6 + 5.6 min; ≈ 14 min over single-source tasks
  1 / 3 / 5. dummy members compressed: 0.56 + 1.02 GB.
- Our repo already has a LOCATA loader (SAC-SAR-SSL code/data_generation/{gen_LOCATA,utils_LOCATA}.py: 2-mic pairs
  3–20 cm from dicit / benchmark2 / eigenmike, tasks 1 / 3 / 5, TDOA labels) from the SAR-SSL codebase — reusable;
  add the dummy 1–3 / 2–4 pairs for a binaural row.
- Fit: dicit / benchmark2 / eigenmike pairs ≈ our sim pair (free field, 3–20 cm); dummy = binaural. Too small for rules
  (task 1 dummy ≈ 27 four-second windows): context / sanity only.

## Draft pilot (NOT launched; needs Yotam's go)
0. **Staging + label check (CPU only):** per scene archive, node-local: download → bsdtar extract `*/static/*_CH{9,13}`
   (+ 10–16 if the augmentation variant is wanted) → resample 16 kHz int16 → tar shard on /scratch200 → delete raw.
   Downloads ≈ 207 GB transient (train ma_speech in 24 scenes ≈ 158, test_raw 8 scenes ≈ 22, val_raw ≈ 27), ≈ 1–2 h at
   60 MB/s; stored ≈ 9 GB (2-ch static) or ≈ 36 GB (8 ch). Geometry / label check on all train scenes (GCC-PHAT vs
   geometric TDOA on 9–13 and 12–16; pass = ≥ 90 % within 1 sample at 16 kHz, per scene listed). LOCATA: range-read
   task 1 / 3 / 5 members of dicit + dummy (≈ 2 GB), convert to 16 kHz.
1. **Pretraining:** ipd16_nosac_rm and ipd16_sac_rm on RealMAN static train clips (24 scenes, 30.1 h, pair 9–13;
   4.112-s crops), SAC-5 as in ipd16_sac (cue stats from RealMAN train), steps matched to the 1× runs.
2. **Eval (frozen linear probes):** RealMAN 8 held-out scenes, static: TDOA (pair 9–13, primary, our sample units), azimuth
   (MAE°, 0–180 half-plane), elevation, distance; probes fit on val (or a held-out part of train scenes). LOCATA tasks 1 / 3 / 5:
   TDOA on dicit pairs (existing loader protocol) + binaural dummy 1–3 (context). Encoders: ipd16_{nosac,sac}_rm,
   ipd16_sac_2x, ipd16_nosac_2x (sim), PinnaNet, GRAM-T binaural-frame, random-init ipd16. Rules to pre-register before
   launch (like the MRSSpeech ones: SAC WINS (real) ≤ 0.90 × nosac MAE; REAL > SIM ≤ 0.90 × ipd16_sac_2x).
3. **Cost:** staging 0 GPU-h (CPU ≈ 2–4 h); pretraining ≈ 12–15 GPU-h per arm at 1×-matched steps (ipd16_sacshuf / 2×
   hit the 12-h limit on RTX 6000 Ada) → ≈ 25–30 GPU-h; evals ≈ 2–3 GPU-h (7 encoders × ≈ 3,200 test + ≈ 3,300 val
   clips + LOCATA) → **≈ 30 GPU-h**. Disk ≤ 9–36 GB data + ≈ 6 GB checkpoints + < 5 GB embeddings + 2 GB LOCATA ≤ 50 GB
   (125 GB free now, 60 GB guard → 65 GB usable).

## Risks / caveats
- Loudspeaker playback (not live talkers), Mandarin; sources mostly in one half-plane (~90 % az 0–195°).
- Geometry verified on one scene / one az range; ring-2 pair 11–15 anomalous (channel mapping) → step 0 decides pairs.
- Our 2-mic pair is a free-field pair on a 32-mic rigid frame (the other mics are present) — close to our sim (free field),
  unlike binaural; PinnaNet / GRAM-T are binaural models fed a non-binaural pair on RealMAN (input mismatch, state it).
- LOCATA is too small for decision rules.
