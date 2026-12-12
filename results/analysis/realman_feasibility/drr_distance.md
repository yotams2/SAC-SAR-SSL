# RealMAN: distance, elevation and DRR probes (REPORT-ONLY)

Request: Yotam, 2026-12-11. No rules are attached. **Nothing here may be used for selection.**
Updated: 2026-12-12 01:05 (DRR §5). Jobs 24048219 (probes) and 24048241 (label check), CPU. Code: SAC-SAR-SSL `scripts/realman/probe_distance.py`, `distance_sens.py`.

| Part | Status |
|---|---|
| Distance probe | done for the baselines; RealMAN runs to be added as their embeddings appear |
| Elevation probe | done; no usable signal |
| DRR probe | **done 12-12** (staging 24059800, report 24060099); see §5. The T60 check fails (positive, not negative) |

## 1. Distance

SAC-trained ipd16 is best: 0.50 m, against 0.56 m without SAC and 0.83 m for predicting the mean.

| Model | val MAE (m) | TEST MAE (m) | scene mean | r | TEST without suspect labels |
|---|---|---|---|---|---|
| ipd16_sac_2x | 0.61 | **0.50** | 0.49 | 0.71 | 0.45 |
| PinnaNet | 0.69 | **0.56** | 0.53 | 0.65 | 0.49 |
| ipd16_nosac_2x | 0.66 | **0.56** | 0.55 | 0.67 | 0.54 |
| GRAM-T | 0.76 | **0.64** | 0.59 | 0.58 | 0.56 |
| ipd16_nosac_rm (collapsed run, context) | 0.93 | **0.72** | 0.71 | 0.43 | 0.67 |
| CCSR+SAC (02010901) | 0.77 | **0.73** | 0.68 | 0.55 | 0.75 |
| CCSR (02041034) | 0.98 | **0.86** | 0.80 | 0.26 | 0.74 |
| untrained ipd16 | 0.95 | **0.89** | 0.87 | 0.20 | 0.83 |
| *predict the train mean* | 1.09 | 0.83 | 0.81 | — | 0.76 |

- **SAC vs no SAC (sim 2×):** the 0.055 m difference has a 95 % interval of 0.010 to 0.097 m.
- **sac_2x vs PinnaNet:** not distinguishable (interval −0.023 to 0.133 m).
- **Both CCSR models** are not reliably better than predicting the mean.
- Intervals are paired bootstraps over source positions, not clips: the 1,528 test clips come from only 116 positions. They do not cover scene-to-scene or training-seed variation (7 scenes, 1 seed).

Protocol: same probe tar, splits, standardisation and alpha grid as the TDOA probe. Alpha is chosen on validation separately for each target. Car scenes and Gym P0011 are excluded.

Baseline count: the request says 9 models; embeddings exist for 7 baselines, plus the collapsed nosac_rm.

**Update 2026-12-12 00:35:** RealMAN runs added: ipd16_sac_rm **0.504 m** and ipd16_sac_sim2rm **0.524 m** (sac_2x 0.503). Scene-bootstrap CIs are in `rules_readout.md`. No valid no-SAC RealMAN run exists: nosac_rm_r2 was stopped by the loss guard.

### Per test scene (MAE, m)
| Scene | labels: mean ± std (m) | ipd16_sac_2x | ipd16_nosac_2x | PinnaNet | train mean |
|---|---|---|---|---|---|
| BadmintonCourt2 | 2.49 ± 1.71 | 0.73 | 0.64 | 0.75 | 1.44 |
| BasketballCourt1 | 1.60 ± 0.47 | 0.40 | 0.48 | 0.59 | 0.67 |
| Classroom3 | 2.17 ± 0.84 | 0.43 | 0.52 | 0.57 | 0.75 |
| Library | 2.26 ± 0.59 | 0.38 | 0.34 | 0.26 | 0.47 |
| LivingRoom5 | 1.41 ± 0.08 | 0.32 | 0.43 | 0.30 | 0.76 |
| OfficeRoom2 | 1.27 ± 0.17 | 0.93 | 1.14 | 0.92 | 0.90 |
| UndergroundParking2 | 1.52 ± 0.47 | 0.25 | 0.31 | 0.32 | 0.66 |

## 2. Distance and elevation labels

Every clip in the three splits has both labels (static-source CSVs, 2024-10 version).

**Distance (m)**

| Split | clips | mean ± std | min / p5 / p25 / median / p75 / p95 / max | between-scene share of variance |
|---|---|---|---|---|
| train | 6000 | 2.17 ± 1.05 | 0.10 / 0.83 / 1.41 / 1.95 / 2.76 / 4.14 / 6.00 | 0.26 |
| val | 1142 | 1.80 ± 1.34 | 0.44 / 0.65 / 1.06 / 1.32 / 2.11 / 6.00 / 6.00 | 0.89 |
| test | 1528 | 1.86 ± 0.98 | 0.71 / 0.87 / 1.24 / 1.48 / 2.19 / 3.69 / 6.00 | 0.20 |

**Elevation (degrees)**

| Split | clips | mean ± std | min / p5 / p25 / median / p75 / p95 / max | between-scene share of variance |
|---|---|---|---|---|
| train | 6000 | 3.62 ± 4.26 | -4.36 / -0.26 / 1.41 / 3.16 / 4.96 / 9.23 / 62.95 | 0.12 |
| val | 1142 | 4.14 ± 3.15 | -1.08 / -0.98 / 2.21 / 3.75 / 6.03 / 9.70 / 14.70 | 0.53 |
| test | 1528 | 2.60 ± 2.07 | -1.59 / -0.85 / 0.89 / 2.72 / 3.62 / 6.50 / 7.66 | 0.35 |

Label problems:
- **Distances of exactly 6.00 m look like a cap:** 39 train, 80 val and 31 test clips. The 80 are all of val BadmintonCourt1; the 31 are in test BadmintonCourt2.
- **One bad position in OfficeRoom3 (train):** 15 clips at 0.10 m and 63° elevation.
- The last column of the distance table drops both, and clips under 0.3 m, from all splits. Every model improves except CCSR+SAC; sac_2x stays best.
- **Validation is a weak guide for distance:** 89 % of its variance is between scenes, so alpha is chosen mostly on scene differences.

## 3. Elevation

Elevation is not readable: no trained model beats predicting the mean. That is expected, because a horizontal mic pair has almost no elevation information and the labels span only a few degrees.

| Model | val MAE (°) | TEST MAE (°) | scene mean | r |
|---|---|---|---|---|
| untrained ipd16 | 2.52 | **1.80** | 1.68 | 0.11 |
| CCSR (02041034) | 2.49 | **2.05** | 1.95 | 0.23 |
| ipd16_nosac_2x | 2.30 | **2.12** | 2.02 | 0.02 |
| ipd16_nosac_rm (collapsed run, context) | 2.42 | **2.13** | 2.06 | -0.14 |
| CCSR+SAC (02010901) | 2.33 | **2.17** | 2.07 | 0.08 |
| ipd16_sac_2x | 2.27 | **2.21** | 2.10 | 0.03 |
| PinnaNet | 2.40 | **2.44** | 2.41 | 0.12 |
| GRAM-T | 2.34 | **2.50** | 2.51 | 0.09 |
| *predict the train mean* | 2.41 | 1.91 | 1.81 | — |

## 4. DRR: what is needed

**Nothing required is staged.** Staging kept only mics 9 and 13; channel 0 was read for the geometry check and then deleted, and `dp_speech` was never downloaded.

`dp_speech` is the direct path **at channel 0** (RealMAN README), one 24-bit file per utterance, in its own archives.

| Download (our probe scenes only) | archives | GB |
|---|---|---|
| `dp_speech` (train 9.95, val 1.37, test 1.37) | 39 | 12.7 |
| clean recordings, to get channel 0 (train 154.4, val_raw 21.2, test_raw 21.3) | 39 | 196.9 |
| **Total, transient** | 78 | **≈ 210** |

- **Why so much:** channel 0 sits inside each scene's 32-channel `.rar`. The archives have no index to fetch one channel cheaply.
- **Time:** about 2–3 h on CPU, 8 at a time, judging by the 12-09 staging.
- **Disk:** downloads stay on the compute nodes and are deleted. Stored on /scratch200: about 2.3 GB for both signals, or a few MB if only the DRR values are kept.

Planned checks once approved:
- dp / channel-0 time alignment and gain (the gain match is assumed until then);
- correlation of each scene's mean DRR with its metadata T60 (expected negative; the basketball courts have no T60);
- recording noise against E_residual, taken from pauses in the clean channel-0 recordings, with the resulting DRR bias.

**Position caveat:** DRR comes from channel 0, the array centre. The embeddings use mics 9 and 13, which are **6 cm** from the centre (the 6-cm ring; 12 cm apart), not 3 cm.

## 5. DRR results (2026-12-12, REPORT-ONLY)

Jobs: staging array 24059800 (39 scenes, node-local, rars deleted after use) and report 24060099 (`drr_aggregate.py` → `probe_ci.py`). Labels: `/scratch200/yotams2/realman/drr/drr_labels.json`, checks: `drr_checks.json`. DRR = 10·log10(E_dp / E_res) on channel 0 at 48 kHz, whole utterance, with `dp_speech` used as given (no shift, no gain fit).

**Coverage:** 22,040 clips staged, no missing tasks; probe split 6,000 / 1,142 / 1,528, all labelled. DRR median −4.1 dB, 5–95 % range −12.9 to +3.1 dB.

### Checks

| Check | Result | Reading |
|---|---|---|
| Alignment | best lag ≠ 0 in 29 % of clips (median 4.5 ms, p95 17.6 ms); the zero-lag correlation is 88 % of the peak (median), but 24 % at p5. Shifting to the peak would change DRR by 0.18 dB (median), 0.96 dB (p95) | the off-zero peaks are mostly reflections; small effect. Kept at lag 0 |
| Gain (least squares, dp → ch0) | p5 / median / p95 0.61 / 1.01 / 1.50 | median matches; spread is reverberant energy correlated with dp |
| Noise | noise share of E_res median 10.6 %, p95 33 %, max 81 %; never above E_res. DRR bias median **+0.49 dB**, p95 **+1.76 dB** (DRR is underestimated) | larger than the smoke test suggested (≈ 1 % in LivingRoom5). Not corrected in the labels; `drr_nc` (noise-corrected) is stored next to them |
| Crop vs whole utterance | r 0.992, median |Δ| 0.23 dB (8,670 clips) | the 4-s crop's DRR ≈ the utterance's |
| **DRR vs source distance within each scene (added 12-12, Yotam)** | **28 / 30 scenes negative**, median Spearman ρ **−0.75** (clip-weighted −0.69; sign test p ≈ 9 × 10⁻⁷; 8,670 probe clips). Positive only in BasketballCourt2 (+0.08) and LivingRoom5 (+0.31), both with distance ranges < 0.6 m. SunkenPlaza1 −0.08 (semi-outdoor), UndergroundParking1 −0.42. Excluding the exact-6.00 m distances changes little (e.g. BadmintonCourt1 −0.80 → −0.75) | **PASSES.** Within a room, DRR falls with distance as expected, so the labels behave like DRR. This replaces the cross-scene T60 check below as the main sanity check (`scripts/realman/drr_vs_dist.py`; `/scratch200/yotams2/realman/drr/drr_vs_dist.json`) |
| **T60 correlation (scene means, n = 28)** | **Pearson +0.33 (log T60 +0.31), Spearman +0.34** | **FAILS the expectation (negative).** Longer-T60 scenes here are large spaces (parking, courts, lobby, auditorium) where the source sits closer to the array than the critical distance would suggest, so room volume, not T60, likely drives DRR across scenes. Not tested; within-scene distance is the cleaner check (§1 labels) |

### Test DRR MAE (dB), scene bootstrap 95 % CI and LOSO range (7 test scenes, 1,528 clips)

| Model | MAE | boot 95 % | LOSO |
|---|---|---|---|
| ipd16_sac_sim2rm | **1.69** | 1.05–2.62 | 1.21–1.81 |
| PinnaNet | 1.69 | 1.17–2.31 | 1.38–1.82 |
| GRAM-T | 1.69 | 1.09–2.48 | 1.29–1.81 |
| ipd16_sac_rm | 1.77 | 1.31–2.31 | 1.50–1.91 |
| CCSR + SAC | 1.98 | 1.35–2.66 | 1.66–2.17 |
| ipd16_sac_2x | 2.07 | 1.45–2.85 | 1.69–2.25 |
| ipd16_nosac_2x | 2.10 | 1.29–3.26 | 1.51–2.29 |
| CCSR | 2.68 | 1.50–4.18 | 1.97–2.97 |
| ipd16_random | 2.86 | 2.40–3.27 | 2.71–2.97 |
| ipd16_nosac_rm (collapsed) | 2.89 | 2.34–3.36 | 2.68–3.03 |
| *predict the train mean* | 4.06 | 3.00–4.83 | 3.79–4.42 |

**Reading:** every trained encoder beats the mean (4.06 dB) and the random encoder (2.86). The top four (sac_sim2rm, PinnaNet, GRAM-T, sac_rm; 1.69–1.77 dB) cannot be separated: their CIs overlap almost entirely. Real-data training moves ipd16 SAC from 2.07 (sac_2x) to 1.69–1.77, consistent with the TDOA direction but not tested by any rule. Unlike TDOA, GRAM-T is level with the best here. Caveats: labels are biased by noise (≈ +0.5 dB median) and come from channel 0 (6 cm from the probed pair); the cross-scene T60 check failed, but the within-scene distance check passes (28 / 30 scenes, median ρ −0.75), so the labels behave like DRR within rooms. Across rooms, volume and geometry dominate.

