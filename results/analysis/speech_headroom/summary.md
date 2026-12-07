### C2 (specobj_c2 s1)

**SC2** (35 classes, ref 1050 / query 1050; base readout mean, 768-d). Base alone: 29.1 (PCA-256: 30.9, 100 % var; probe registry 28.4).

| block | n feat | block alone | base ⊕ block | **Δacc** | Δ bal. acc | PCA-256 ⊕ block | Δacc (PCA-256) |
|---|---|---|---|---|---|---|---|
| speaker-paralinguistic | 123 | 33.8 | 32.7 | **+3.5** | +3.5 | 37.1 | +6.3 |
| content-ish | 10 | 6.9 | 30.2 | **+1.0** | +1.0 | 31.0 | +0.2 |
| room | 13 | 6.1 | 28.1 | **-1.0** | -1.0 | 28.9 | -2.0 |
| level-noise | 4 | 5.7 | 29.7 | **+0.6** | +0.6 | 30.3 | -0.6 |
| spatial-interaural | 76 | 5.2 | 24.5 | **-4.7** | -4.7 | 27.3 | -3.5 |
| eGeMAPS-88 | 88 | 25.5 | 29.3 | **+0.2** | +0.2 | 32.6 | +1.7 |
| eGeMAPS-18 | 18 | 25.0 | 32.5 | **+3.3** | +3.3 | 35.8 | +5.0 |
| ALL-226 | 226 | 30.1 | 32.5 | **+3.3** | +3.3 | 35.4 | +4.6 |

→ **HEADROOM** (max Δ +3.5, speaker-paralinguistic); PCA-256 check: HEADROOM (max Δ +6.3, speaker-paralinguistic) → agree.

**SID** (200 classes, ref 1600 / query 800; base readout rowcat, 6144-d). Base alone: 39.5 (PCA-256: 41.8, 98 % var; probe registry 38.6).

| block | n feat | block alone | base ⊕ block | **Δacc** | Δ bal. acc | PCA-256 ⊕ block | Δacc (PCA-256) |
|---|---|---|---|---|---|---|---|
| speaker-paralinguistic | 123 | 29.1 | 41.2 | **+1.8** | +1.8 | 44.9 | +3.1 |
| content-ish | 10 | 2.0 | 40.2 | **+0.8** | +0.8 | 42.2 | +0.5 |
| room | 13 | 1.0 | 39.5 | **+0.0** | +0.0 | 41.2 | -0.5 |
| level-noise | 4 | 1.0 | 39.1 | **-0.4** | -0.4 | 41.8 | +0.0 |
| spatial-interaural | 76 | 0.8 | 39.9 | **+0.4** | +0.4 | 39.4 | -2.4 |
| eGeMAPS-88 | 88 | 17.4 | 39.9 | **+0.4** | +0.4 | 43.0 | +1.2 |
| eGeMAPS-18 | 18 | 17.2 | 39.1 | **-0.4** | -0.4 | 43.6 | +1.9 |
| ALL-226 | 226 | 19.0 | 40.8 | **+1.2** | +1.2 | 42.0 | +0.2 |

→ **SMALL** (max Δ +1.8, speaker-paralinguistic); PCA-256 check: HEADROOM (max Δ +3.1, speaker-paralinguistic) → **disagree**.

**ER** (4 classes, ref 1000 / query 1085; base readout rowcat, 6144-d). Base alone: 51.7 (PCA-256: 48.5, 98 % var; probe registry 53.1).

| block | n feat | block alone | base ⊕ block | **Δacc** | Δ bal. acc | PCA-256 ⊕ block | Δacc (PCA-256) |
|---|---|---|---|---|---|---|---|
| speaker-paralinguistic | 123 | 50.9 | 50.0 | **-1.7** | -1.6 | 50.2 | +1.8 |
| content-ish | 10 | 38.6 | 51.6 | **-0.1** | -0.0 | 49.4 | +0.9 |
| room | 13 | 33.2 | 51.8 | **+0.1** | +0.0 | 49.7 | +1.2 |
| level-noise | 4 | 41.8 | 51.8 | **+0.1** | +0.1 | 49.2 | +0.7 |
| spatial-interaural | 76 | 37.1 | 52.5 | **+0.8** | +0.9 | 48.2 | -0.3 |
| eGeMAPS-88 | 88 | 49.4 | 51.1 | **-0.6** | -0.4 | 49.5 | +1.0 |
| eGeMAPS-18 | 18 | 44.3 | 51.6 | **-0.1** | -0.0 | 48.7 | +0.2 |
| ALL-226 | 226 | 51.7 | 51.6 | **-0.1** | -0.4 | 50.3 | +1.8 |

→ **NO HEADROOM** (max Δ +0.8, spatial-interaural); PCA-256 check: SMALL (max Δ +1.8, ALL-226) → **disagree**.

### GRAM-T binaural-frame

**SC2** (35 classes, ref 1050 / query 1050; base readout gramt last layer, mean over real time tokens, 8 x 768, 6144-d). Base alone: 73.1 (PCA-256: 73.7, 87 % var; probe registry 71.2).

| block | n feat | block alone | base ⊕ block | **Δacc** | Δ bal. acc | PCA-256 ⊕ block | Δacc (PCA-256) |
|---|---|---|---|---|---|---|---|
| speaker-paralinguistic | 123 | 33.8 | 73.2 | **+0.1** | +0.1 | 69.7 | -4.0 |
| content-ish | 10 | 6.9 | 72.8 | **-0.4** | -0.4 | 71.7 | -2.0 |
| room | 13 | 6.1 | 73.1 | **+0.0** | +0.0 | 73.3 | -0.4 |
| level-noise | 4 | 5.7 | 72.8 | **-0.4** | -0.4 | 71.8 | -1.9 |
| spatial-interaural | 76 | 5.2 | 72.0 | **-1.1** | -1.1 | 69.0 | -4.7 |
| eGeMAPS-88 | 88 | 25.5 | 71.9 | **-1.2** | -1.2 | 67.7 | -6.0 |
| eGeMAPS-18 | 18 | 25.0 | 72.9 | **-0.3** | -0.3 | 71.8 | -1.9 |
| ALL-226 | 226 | 30.1 | 73.3 | **+0.2** | +0.2 | 67.5 | -6.2 |

→ **NO HEADROOM** (max Δ +0.2, ALL-226); PCA-256 check: NO HEADROOM (max Δ -0.4, room) → agree.

**SID** (200 classes, ref 1600 / query 800; base readout gramt last layer, mean over real time tokens, 8 x 768, 6144-d). Base alone: 68.1 (PCA-256: 72.6, 91 % var; probe registry 62.4).

| block | n feat | block alone | base ⊕ block | **Δacc** | Δ bal. acc | PCA-256 ⊕ block | Δacc (PCA-256) |
|---|---|---|---|---|---|---|---|
| speaker-paralinguistic | 123 | 29.1 | 68.1 | **+0.0** | +0.0 | 67.4 | -5.2 |
| content-ish | 10 | 2.0 | 68.1 | **+0.0** | +0.0 | 71.4 | -1.2 |
| room | 13 | 1.0 | 67.5 | **-0.6** | -0.6 | 72.4 | -0.2 |
| level-noise | 4 | 1.0 | 67.5 | **-0.6** | -0.6 | 73.0 | +0.4 |
| spatial-interaural | 76 | 0.8 | 67.8 | **-0.4** | -0.4 | 65.8 | -6.9 |
| eGeMAPS-88 | 88 | 17.4 | 66.2 | **-1.9** | -1.9 | 67.2 | -5.4 |
| eGeMAPS-18 | 18 | 17.2 | 66.6 | **-1.5** | -1.5 | 73.2 | +0.6 |
| ALL-226 | 226 | 19.0 | 67.5 | **-0.6** | -0.6 | 61.9 | -10.8 |

→ **NO HEADROOM** (max Δ +0.0, speaker-paralinguistic); PCA-256 check: NO HEADROOM (max Δ +0.6, eGeMAPS-18) → agree.

**ER** (4 classes, ref 1000 / query 1085; base readout gramt last layer, mean over real time tokens, 8 x 768, 6144-d). Base alone: 58.6 (PCA-256: 57.3, 90 % var; probe registry 62.9).

| block | n feat | block alone | base ⊕ block | **Δacc** | Δ bal. acc | PCA-256 ⊕ block | Δacc (PCA-256) |
|---|---|---|---|---|---|---|---|
| speaker-paralinguistic | 123 | 50.9 | 58.5 | **-0.1** | -0.1 | 55.9 | -1.4 |
| content-ish | 10 | 38.6 | 58.6 | **+0.0** | +0.1 | 56.7 | -0.6 |
| room | 13 | 33.2 | 58.4 | **-0.2** | -0.1 | 57.2 | -0.1 |
| level-noise | 4 | 41.8 | 58.2 | **-0.4** | -0.3 | 58.7 | +1.4 |
| spatial-interaural | 76 | 37.1 | 58.1 | **-0.6** | -0.2 | 55.3 | -2.0 |
| eGeMAPS-88 | 88 | 49.4 | 58.7 | **+0.1** | +0.1 | 55.2 | -2.1 |
| eGeMAPS-18 | 18 | 44.3 | 58.6 | **+0.0** | +0.0 | 55.1 | -2.2 |
| ALL-226 | 226 | 51.7 | 57.9 | **-0.7** | -0.3 | 56.7 | -0.6 |

→ **NO HEADROOM** (max Δ +0.1, eGeMAPS-88); PCA-256 check: NO HEADROOM (max Δ +1.4, level-noise) → agree.

### Verdicts

| base | SC2 | SID | ER |
|---|---|---|---|
| C2 (specobj_c2 s1) | **HEADROOM** (+3.5, speaker-paralinguistic); PCA HEADROOM (+6.3) | **SMALL** (+1.8, speaker-paralinguistic); PCA HEADROOM (+3.1) | **NO HEADROOM** (+0.8, spatial-interaural); PCA SMALL (+1.8) |
| GRAM-T binaural-frame | **NO HEADROOM** (+0.2, ALL-226); PCA NO HEADROOM (-0.4) | **NO HEADROOM** (+0.0, speaker-paralinguistic); PCA NO HEADROOM (+0.6) | **NO HEADROOM** (+0.1, eGeMAPS-88); PCA NO HEADROOM (+1.4) |

### Top-10 features of the best block (standardised coefficient L2 norm over classes, base ⊕ block fit, full base)

- **C2 (specobj_c2 s1), SC2, speaker-paralinguistic (Δ +3.5):** mfcc3_std (1.22), mfcc4_std (1.13), mfcc2_std (1.12), ltas_b04 (1.11), mfcc5_std (1.10), ltas_b08 (1.06), ltas_b07 (1.04), mfcc6_std (1.04), ltas_b06 (1.03), mfcc7_std (1.02)
- **C2 (specobj_c2 s1), SID, speaker-paralinguistic (Δ +1.8):** egemaps88_mfcc2_sma3_stddevNorm (0.35), mfcc3_std (0.31), mfcc11_std (0.31), mfcc9_std (0.31), mfcc10_std (0.30), mfcc6_std (0.30), egemaps88_mfcc4_sma3_stddevNorm (0.30), mfcc4_std (0.29), mfcc12_std (0.29), egemaps88_loudness_sma3_stddevFallingSlope (0.29)
- **C2 (specobj_c2 s1), ER, spatial-interaural (Δ +0.8):** gcc_curve_+13 (0.03), gcc_curve_+16 (0.02), gcc_curve_+11 (0.02), ipd_cos_b3 (0.02), ild_b3 (0.02), gcc_curve_-03 (0.02), gcc_curve_-10 (0.02), ipd_sin_b5 (0.02), ipd_sin_b2 (0.02), gcc_curve_+07 (0.02)
- **GRAM-T binaural-frame, SC2, ALL-226 (Δ +0.2):** ltas_b05 (0.06), mod_4_16 (0.06), egemaps88_mfcc2V_sma3nz_stddevNorm (0.06), egemaps88_mfcc3_sma3_stddevNorm (0.06), ltas_b07 (0.06), mod_0.5_4 (0.06), mfcc12_std (0.06), gcc_curve_-14 (0.06), ild_b5 (0.06), ltas_b06 (0.06)
- **GRAM-T binaural-frame, SID, speaker-paralinguistic (Δ +0.0):** egemaps88_logRelF0-H1-H2_sma3nz_amean (0.11), egemaps88_mfcc2_sma3_stddevNorm (0.10), mfcc3_std (0.10), mfcc6_std (0.10), mfcc7_std (0.10), mfcc9_std (0.10), mfcc10_std (0.10), mfcc11_std (0.10), egemaps88_mfcc3_sma3_stddevNorm (0.09), mfcc4_std (0.09)
- **GRAM-T binaural-frame, ER, eGeMAPS-88 (Δ +0.1):** egemaps88_hammarbergIndexV_sma3nz_stddevNorm (0.02), egemaps88_spectralFluxV_sma3nz_amean (0.02), egemaps88_jitterLocal_sma3nz_amean (0.02), egemaps88_F0semitoneFrom27.5Hz_sma3nz_stddevRisingSlope (0.02), egemaps88_mfcc4_sma3_stddevNorm (0.01), egemaps88_F0semitoneFrom27.5Hz_sma3nz_stddevFallingSlope (0.01), egemaps88_F0semitoneFrom27.5Hz_sma3nz_meanFallingSlope (0.01), egemaps88_F1bandwidth_sma3nz_stddevNorm (0.01), egemaps88_mfcc2V_sma3nz_stddevNorm (0.01), egemaps88_logRelF0-H1-A3_sma3nz_stddevNorm (0.01)

### 12-03 reproduction (C2 ⊕ eGeMAPS-18, primary readout)

| task | 12-03 base | 12-03 Δ | now base | now Δ |
|---|---|---|---|---|
| SC2 | 29.2 | +3.3 | 29.1 | +3.3 |
| SID | 40.0 | -0.8 | 39.5 | -0.4 |
| ER | 51.7 | -0.1 | 51.7 | -0.1 |
### Missingness follow-up (best block ⊕ binary NaN indicators for block features > 10 % NaN on ref)

| base | task | best block | n indicators | Δ block | Δ block ⊕ indicators | change | indicators alone | top indicators |
|---|---|---|---|---|---|---|---|---|
| C2 (specobj_c2 s1) | SC2 | speaker-paralinguistic | 0 | +3.5 | = | 0 (no feature > 10 % NaN) | – | – |
| C2 (specobj_c2 s1) | SID | speaker-paralinguistic | 0 | +1.8 | = | 0 (no feature > 10 % NaN) | – | – |
| C2 (specobj_c2 s1) | ER | spatial-interaural | 0 | +0.8 | = | 0 (no feature > 10 % NaN) | – | – |
| GRAM-T binaural-frame | SC2 | ALL-226 | 7 | +0.2 | +0.4 | **+0.2** | 3.8 | early_late_db, tail_flatness, decay_slope_1000 |
| GRAM-T binaural-frame | SID | speaker-paralinguistic | 0 | +0.0 | = | 0 (no feature > 10 % NaN) | – | – |
| GRAM-T binaural-frame | ER | eGeMAPS-88 | 0 | +0.1 | = | 0 (no feature > 10 % NaN) | – | – |

SC2: features > 10 % NaN on ref (7): decay_slope_4000 [room, 58 %], decay_slope_2000 [room, 52 %], decay_slope_1000 [room, 32 %], early_late_db [room, 25 %], tail_flatness [room, 25 %], decay_slope_500 [room, 20 %], decay_slope_250 [room, 18 %]

SID: features > 10 % NaN on ref (5): decay_slope_4000 [room, 39 %], decay_slope_2000 [room, 30 %], early_late_db [room, 18 %], tail_flatness [room, 17 %], decay_slope_1000 [room, 11 %]

ER: features > 10 % NaN on ref (8): decay_slope_4000 [room, 56 %], decay_slope_2000 [room, 54 %], early_late_db [room, 42 %], tail_flatness [room, 42 %], decay_slope_1000 [room, 38 %], decay_slope_500 [room, 29 %], decay_slope_250 [room, 26 %], decay_t60 [room, 18 %]