# Speech headroom beyond C2 and GRAM-T (Yotam 2026-12-07 09:35, pre-registered; decisions 0a6c451, addendum b145257)

**Question.** Do hand-crafted clip-level features add linearly readable information about SC2 / SID / ER beyond (a) C2
and (b) GRAM-T embeddings? I.e. is there speech headroom for SAC-type cues?

**Rule (per base, per task; full-dimensional base primary):** HEADROOM = some block adds ≥ 3.0 points; NO HEADROOM = every
block adds < 1.5; otherwise SMALL. PCA-256 base = check.

## Verdicts

| base | SC2 | SID | ER |
|---|---|---|---|
| C2 (specobj_c2 s1) | **HEADROOM** (+3.5, speaker-paralinguistic) | **SMALL** (+1.8, speaker-paralinguistic) | **NO HEADROOM** (+0.8, spatial-interaural) |
| ↳ PCA-256 check | HEADROOM (+6.3) — agrees | HEADROOM (+3.1) — **disagrees** | SMALL (+1.8, ALL-226) — **disagrees** |
| GRAM-T binaural-frame | **NO HEADROOM** (+0.2, ALL-226) | **NO HEADROOM** (+0.0) | **NO HEADROOM** (+0.1, eGeMAPS-88) |
| ↳ PCA-256 check | NO HEADROOM (−0.4) — agrees | NO HEADROOM (+0.6) — agrees | NO HEADROOM (+1.4) — agrees |

**12-03 reproduction:** C2 ⊕ eGeMAPS-18 on SC2 = **+3.3 again** (base 29.1 vs 29.2). SID −0.4 (12-03 −0.8; base 39.5 vs
40.0), ER −0.1 (same). The SC2 result reproduces; the small SID shift comes from fitting the same 6,144-d model again
(base accuracy moved by 0.5 between runs of the same code).

## Takeaways

1. **GRAM-T has no linear speech headroom from hand-crafted features.** No block adds more than +0.2 points on any task.
   This holds for eGeMAPS, MFCC/LTAS, the content-ish, room and level features, and all 226 together, and the PCA-256
   check agrees. Everything these features carry about the speech labels, GRAM-T already makes linearly readable.
   SAC-type clip cues are unlikely to help GRAM-T on speech. Its only headroom is spatial (TDOA, 12-05).
2. **C2's headroom is SC2 only, and it is spectral-envelope dynamics, not prosody.** The best block (+3.5; +6.3 with
   PCA-256) is led by the standard deviations of MFCCs 2–7 and long-term-average-spectrum bands 4–8. F0 / voice-quality
   features are not among the top 10. SID is borderline: +1.8 with the full base, +3.1 with PCA-256, so it depends on
   regularisation. ER has none. This lines up with the 12-03 exploratory note that C4's gain over C2 matches on SC2.
3. **Missing values do not change the picture.** Only room-family decay features are missing in > 10 % of clips. Every
   speaker/paralinguistic and F0 feature is below 10 %, so the "F0 missing on unvoiced SC2 clips" path does not arise. In
   the one cell where the best block has such features (GRAM-T SC2, ALL-226, 7 indicators), Δ moves +0.2 → +0.4, and the
   indicators alone score 3.8 % (chance 2.9 %).

## Method

- **Data.** Atlas binaural-mid speech-probe draws: SC2 35 classes, ref 1,050 / query 1,050; SID 200 speakers,
  1,600 / 800; ER fold 1, 4 classes, 1,000 / 1,085. Fit on ref, score on query.
- **Readouts.** C2: SC2 mean (768-d), SID / ER 8-row concat (6,144-d) = the probe readouts, as on 12-03. GRAM-T: its
  speech-probe readout for all three tasks: `_gramt_batch`, last layer, mean over the time tokens covering real audio,
  8 × 768 = 6,144-d, SC2 = DC-removed first 1 s. The GRAM-T embeddings were extracted on CPU in fp32 (job 23951174), the
  same way as the 12-05 spatial headroom; the probe ran GPU fp16. No GPU job was used.
- **Blocks.** The 5 atlas families partition the 226 features: speaker-paralinguistic 123, content-ish 10, room 13,
  level-noise 4, spatial-interaural 76. Also eGeMAPS-88, eGeMAPS-18 as trained (training-code cues, not in the families),
  and ALL-226. NaN → ref median; winsorise at the ref 0.5 / 99.5 percentiles; standardise (atlas).
- **Fits.** Logistic regression, C by 5-fold CV on ref (LogisticRegressionCV, Cs logspace(−3, 2, 8)). Δ = acc(base ⊕ block)
  − acc(base). Full path = the 12-03 code. PCA-256: base winsorised + standardised, PCA fitted on ref (label-free),
  block appended, re-standardised.
- **Top features.** Ranked by the L2 norm over classes of each feature's standardised coefficient in the base ⊕ block fit
  (not drop-one).
- **Missingness follow-up** (Yotam 10:05; the main jobs had already started, so it covers the best block per base × task
  only): one binary isnan indicator per block feature > 10 % NaN on ref, appended to base ⊕ block. The base ⊕ block refit
  matched the stored accuracy.
- **Code.** SAC-SAR-SSL scripts/speech_headroom (d269e9c, 222fcaf). Jobs 23951174–89, 23951663–68, aggregate 23951190, all
  CPU at nice 100. 23951182 / 84 launch-failed on compute-0-392 and were re-released at 11:03 with that node excluded.
  Raw per-run JSON in runs/.

## Caveats

- **Base accuracies are this analysis's own, not the registry probe numbers.** C2 29.1 / 39.5 / 51.7 vs registry
  28.4 / 38.6 / 53.1 (2-seed mean). GRAM-T 73.1 / 68.1 / 58.6 vs 71.2 / 62.4 / 62.9: SID is +5.7 and ER −4.3. The
  classifier / CV settings differ, and GRAM-T was extracted in fp32 vs the probe's fp16; the cause was not investigated.
  Δ is always taken within one setting.
- **One C is shared by the whole concatenation**, so adding many weak columns can lower accuracy. This explains the large
  negative Δs under PCA-256 for GRAM-T (ALL-226 −10.8 on SID). Δ is therefore a conservative (lower-bound) estimate of the
  linear information a block adds.
- **C2 SID and ER flip category between the full and PCA-256 bases.** Read them as "borderline", not as firm SMALL / NO.

## Full tables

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