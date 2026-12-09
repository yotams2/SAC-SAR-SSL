# RealMAN cue diagnostics (2026-12-09)

Request: Yotam ~12:15. Rules were pre-registered in decisions 12:19 (8f0817b), before anything was computed. Labels-only exclusion was decided 15:15.
Job: 24011745, CPU, 64 min, 16:10–17:15. Output: `/scratch200/yotams2/realman/cue_diagnostics.json`.
Code: SAC-SAR-SSL `scripts/realman/cue_diagnostics.py` (626f4cf / afd54af).

**Data**
- **RealMAN:** 25,600 of the 50,000 pretraining clips, training scenes only. Each clip is pair 9–13 with training-scene noise at SNR U(15, 30) dB.
- **Sim reference:** 25,600 clips from the 1× set (simu_pretrain.tar), with noise already added at U(15, 30) dB.
- **Sampling:** seed 20261209 for both sets.

**Cues.** The 5 SAC cues are computed with the trainer's own code path (`stft_reim` → `spatial_features_from_stft`).

**Label TDOA**
- **RealMAN:** geometric TDOA of pair 9–13, computed from the camera azimuth, elevation and distance.
- **Sim:** the simulated TDOA.
- **Excluded from the label metrics:** 634 RealMAN clips (Car-Electric, and Gym session P0011). They still count in every target statistic.

## Verdict: neither rule fires, so the 3 GPU runs are allowed

| Rule (pre-registered) | Value | Threshold | Fires? |
|---|---|---|---|
| CUE UNUSABLE: RealMAN TDOA-cue R² < 0.5 × sim R² | 0.930 vs 0.919 (ratio 1.01) | ratio < 0.5 | no |
| SCENE-DOMINATED: same-scene share of off-diagonal target mass ≥ 50 % AND ≥ 3× the pair share | 10.3 % mass vs 6.1 % of pairs (1.68×) | ≥ 50 % and ≥ 3× | no |

## 1. Cue reliability (label-valid clips only)

| | RealMAN (n 24,966) | Sim 1× (n 25,600) |
|---|---|---|
| TDOA cue R² (linear fit) | **0.930** | **0.919** |
| fit slope / intercept | −1.009 / −5.9 µs | −0.997 / −1.4 µs |
| MAE, sign flipped (µs) | 29.4 (median 20.8) | 29.2 (median 18.5) |
| within one 16-kHz sample (sign flipped) | 94.9 % | 94.2 % |
| label TDOA std (µs) | 248 | 221 |
| R² vs label TDOA: coherence low / mid / high, GCC max | 0.001 / 0.001 / 0.000 / 0.002 | 0.002 / 0.001 / 0.001 / 0.001 |

**Sign convention:** the SAC `tdoa` cue has the opposite sign to our TDOA convention on both datasets (slope −1). So R² against the raw cue is −2.8, while with the sign flipped it is 0.93 / 0.92. This does not affect training, because SAC only uses distances between cues.

**Other cues:** the other four are room or level cues. As expected, they carry no direction information.

**Per scene** (TDOA-cue linear R², and within one sample with the sign flipped):

| Scene | R² | within one sample |
|---|---|---|
| Cafeteria1 | 0.99 | 99.9 % |
| OfficeLobby | 0.99 | 99.6 % |
| Gym (P0011 excluded) | 0.99 | 99.8 % |
| Classroom2 | 0.99 | 99.9 % |
| SunkenPlaza1 | 0.98 | 99.8 % |
| Market | 0.98 | 96.4 % |
| BadmintonCourt1 | 0.98 | 99.8 % |
| UndergroundParking1 | 0.98 | 99.6 % |
| Bus-Electric | 0.96 | 88.6 % |
| LivingRoom7 | 0.96 | 99.4 % |
| OfficeRoom4 | 0.95 | 95.8 % |
| LivingRoom8 | 0.95 | 97.9 % |
| LivingRoom1 | 0.94 | 95.9 % |
| LivingRoom3 | 0.93 | 89.3 % |
| Classroom1 | 0.91 | 96.5 % |
| Auditorium | 0.90 | 91.5 % |
| OfficeRoom3 | 0.86 | 84.5 % |
| LivingRoom6 | 0.86 | 96.7 % |
| LivingRoom4 | 0.82 | 86.8 % |
| LivingRoom2 | 0.77 | 97.5 % (n 40) |
| Car-Electric | — | excluded (no labels) |

The lowest R² values come from a narrow label spread (LivingRoom6 label std 117 µs, LivingRoom2 133 µs). LivingRoom4's low value is the endfire bias found in the step 0b check.

## 2. What SAC's targets see

**Source positions** (static-utterance azimuths clustered within 2°):
- 496 positions in the 21 training scenes, from 2 per scene (Car-Electric) to 56 (OfficeLobby). Median about 20 per scene.
- Utterances per position: the per-scene median ranges from 5 to 269.
- Pretraining clips per position: the per-scene median ranges from 7.5 (LivingRoom2) to 608 (Car-Electric).
- Full per-scene table: `cue_diagnostics.json` → `positions`.

**Between-group share of each cue's variance (η²)**

| Cue | RealMAN, between scenes | RealMAN, between positions | Sim, between rooms | Sim, between T60 × volume cells (stand-in) |
|---|---|---|---|---|
| coherence_low | 0.30 | 0.75 | 1 (trivial) | 0.03 |
| coherence_mid | 0.45 | 0.73 | 1 (trivial) | 0.06 |
| coherence_high | 0.35 | 0.68 | 1 (trivial) | 0.28 |
| gcc_phat_max | 0.20 | 0.73 | 1 (trivial) | 0.05 |
| tdoa | 0.17 | 0.95 | 1 (trivial) | 0.002 |

- **The sim has one room per clip:** all 50,000 rooms in the 1× set are distinct. So its between-room η² is 1 by construction, and there are no same-room pairs. The stand-in grouping (12 cells) is the sim reference, as pre-registered.
- **RealMAN's room cues are far more scene-bound than the sim's:** they are 0.2–0.45 between scenes, against ≤ 0.28 between the sim's T60 × volume cells. That is expected with 21 real rooms against 50,000 simulated ones.

**SAC target weights.** 200 batches of 128 were drawn as a random partition, using the trainer's kernel exactly: cues normalised with the stats each run uses, clamped to ±1, w = exp(−(‖Δc‖ / 0.613)²), rows normalised over j ≠ i.

| | RealMAN | Sim 1× |
|---|---|---|
| same-scene (sim: same-room) pairs: target mass / pair share / ratio | **10.3 % / 6.1 % / 1.68×** | 0 / 0 / — (rooms unique) |
| same-scene-same-position pairs | 2.0 % / 0.53 % / 3.86× | — |
| stand-in T60 × volume cells | — | 10.0 % / 8.8 % / 1.14× |
| effective positives per anchor (1 / Σw²) | 54.8 | 59.9 |

**Cue normalisation stats** (mean / std):

| Cue | RealMAN (recomputed the trainer's way) | Sim (ipd16_sac's) |
|---|---|---|
| coherence_low | 0.945 / 0.024 | 0.818 / 0.067 |
| coherence_mid | 0.629 / 0.127 | 0.515 / 0.136 |
| coherence_high | 0.639 / 0.152 | 0.356 / 0.072 |
| gcc_phat_max | 0.248 / 0.088 | 0.155 / 0.063 |
| tdoa (µs) | 7 / 241 | 16 / 212 |

RealMAN pairs are much more coherent, especially at high frequency. Each run normalises with its own dataset's stats. Note that sim2rm keeps sac_2x's input stats, while its cue stats are recomputed on RealMAN.

## Reading

- **The TDOA cue is as reliable on real recordings as in simulation.** R² is 0.93 vs 0.92 and MAE 29 µs on both.
- **Targets lean towards same-scene pairs, but mildly.** Same-scene pairs get 1.7× their share of target mass, against 1.1× for the sim's T60 × volume cells. The kernel uses all 5 cues, and TDOA varies within each scene (its scene η² is only 0.17), which keeps the targets from being scene-dominated.
- **Same position is the main concentration.** Same-scene-same-position pairs get 3.9× their pair share, but they are only 0.5 % of pairs, so 2 % of the mass.
- **The effective number of positives** is similar on both datasets (55 vs 60).
