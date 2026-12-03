# Cue atlas (Yotam 2026-12-02 23:20; additions 23:37, 23:45; 12-03 00:11)

**§4 verdict (12-03 00:47, read 00:49): FAILS.** Spatial ρ = 0.22, top-5 overlap 0/5; speech ρ = −0.58, 0/5. Takeaways at the end.

Diagnostic study, CPU only, no training. Which clip-level features carry downstream-label information (§2, labels used
for DIAGNOSIS only), and whether a LABEL-FREE score on the pretraining data alone (§3: ICC × novelty) finds the same
features (§4, pre-registered: WORKS = Spearman ρ ≥ 0.5 AND ≥ 3 of the label-based top-5 in the label-free top-5, in both
the spatial and speech task families; PARTIAL = one family; else FAILS). No cue set is changed from this.

Code: `SAC-SAR-SSL/scripts/cue_atlas/` (features.py: every feature's method and parameters; extract.py: clip sets;
label_relevance.py: §2; train_cues.py: SAC-5 / eGeMAPS-18 as the training code computes them; embeddings.py: pooled
ipd16_nosac / C2 embeddings; label_free.py: §3; verdict.py: §4 and the tables below; chain jobs 23885364 → 23885421). Features: `/scratch200/yotams2/SAC-SAR-SSL/exp/cue_atlas/feats_*.npz`.

## Features (§1)
226 hand-crafted features per binaural clip in 5 families: spatial-interaural (76: GCC-PHAT lag / peak / ±1 ms curve,
per-band ILD, IPD circular mean + variance, magnitude-squared coherence, 80-ms IACC), room (13: CDR per band,
free-decay slopes and T60, early/late proxy, tail flatness, number of free decays), speaker-paralinguistic (123:
eGeMAPS-88 via opensmile, MFCC 13 mean / std, LTAS 16 bands), content-ish (10: modulation spectrum, voicing / rhythm
rates), level-noise (4: RMS, dynamic range, WADA-SNR, eGeMAPS equivalent level). Plus the training cues (12-03): SAC-5 (ipd16_sac's 5 cues, its normalisation and clamp; family spatial-interaural) and
eGeMAPS-18 (the mono eg18 / C4 cues, eg18_stats normalisation; family speaker-paralinguistic) → 249 features in §3 / §4. Left out: SRMR (no installable standard implementation; Yotam 23:37), a standard blind T60 (none
available; the free-decay T60 stands in).

## Label relevance (§2)
Spatial tasks: test split = 20 rooms only (T60 / ABS take 20 distinct values there), so R² is also reported from
grouped-by-room 5-fold CV on the train subset (250 rooms; Yotam 23:45); the grouped-CV numbers are the label relevance
for §4. All features winsorised at the fit part's 0.5 / 99.5 percentiles (inside each fold): eGeMAPS
coefficient-of-variation features ("stddevNorm") reach |z| ~ 3,000 on single clips and broke one grouped fold before this.

**Spatial tasks, cue-only ridge per family — R², grouped-CV (250 rooms) / 20-room test** (fit set 4,000 clips, 16 per room):

| Family (n) | TDOA | T60 | DRR | C50 | ABS |
|---|---|---|---|---|---|
| spatial-interaural (76) | **0.93** / 0.93 | 0.39 / 0.26 | **0.61** / 0.58 | 0.73 / 0.70 | 0.34 / 0.06 |
| room (13) | 0.00 / 0.00 | 0.58 / 0.48 | 0.33 / 0.30 | 0.69 / 0.59 | 0.44 / 0.22 |
| speaker-paralinguistic (123) | 0.00 / 0.00 | **0.61** / 0.51 | 0.34 / 0.29 | **0.74** / 0.64 | **0.47** / 0.15 |
| content-ish (10) | 0.00 / 0.00 | 0.43 / 0.32 | 0.25 / 0.21 | 0.51 / 0.45 | 0.32 / 0.05 |
| level-noise (4) | 0.00 / 0.00 | 0.06 / −0.01 | 0.03 / 0.02 | 0.06 / −0.02 | 0.04 / −0.07 |
| all 226 | 0.92 / 0.93 | 0.72 / 0.66 | 0.64 / 0.61 | 0.89 / 0.85 | 0.55 / 0.29 |

Top single features (grouped-CV R² / test R²): TDOA gcc_lag 0.92 / 0.93, then sin IPD 500 Hz–2 kHz (0.44–0.66);
T60 n_free_decays 0.53 / 0.44, coherence 4–8 kHz 0.30 / 0.16, 4-kHz decay slope 0.27 / 0.08; DRR coherence 4–8 kHz
0.50 / 0.47, 2.9–4 kHz 0.43 / 0.40, GCC-PHAT peak height 0.30 / 0.21; C50 coherence 4–8 kHz 0.65 / 0.62, 2.9–4 kHz
0.56 / 0.49, n_free_decays 0.54 / 0.44; ABS n_free_decays 0.40 / 0.19, coherence 4–8 kHz 0.29 / 0.06. The 20-room test
understates every room-level task (ABS most: 0.55 vs 0.29 for all features). The free-decay T60 estimate itself carries
almost nothing (T60 0.01): the NUMBER of clean decays found (a reverberance proxy) is what tracks T60, not the fitted
slope. CDR is weak (best band DRR 0.20, C50 0.24).

**Speech tasks, cue-only logistic regression per family — query accuracy, binaural mid / CLEAN mono** (fit on the probe's
ref draw, scored on its query draw; C by 5-fold CV on ref; SC2 1,050 / 1,050, 35 classes; SID 1,600 / 800, 200
speakers; ER 1,000 / 1,085, 4 classes, majority 35.4 %):

| Family | SC2 (chance 2.9) | SID (chance 0.5) | ER (majority 35.4) |
|---|---|---|---|
| speaker-paralinguistic (123) | **33.8** / 42.1 | **29.1** / 26.3 | **50.9** / 51.6 |
| content-ish (10 binaural / 7 mono) | 6.9 / 12.5 | 2.0 / 1.9 | 38.6 / 39.8 |
| level-noise (4) | 5.7 / 3.2 | 1.0 / 1.1 | 41.8 / 42.7 |
| room (13, binaural only) | 6.1 | 1.0 | 33.2 |
| spatial-interaural (76, binaural only) | 5.2 | 0.7 | 37.1 |
| all features | 30.1 / 41.9 | 19.0 / 24.7 | 51.7 / 52.4 |

Reverberation costs the spectral features 8.3 SC2 points (42.1 → 33.8); SID is HIGHER on binaural mid (29.1 vs 26.3,
cf. amba's +8.1 SID on binaural vs clean mono); ER is unchanged. "All features" below the paralinguistic family on SC2 /
SID = overfitting with 8 ref clips per speaker. For reference, the learned encoders' linear probes: ipd16_sac SC2 / SID
/ ER 19.4 / 13.0 / 51.3, C2 (2-seed) 28.4 / 38.6 / 53.1. eGeMAPS-88 alone and eGeMAPS-18 (training code): see the subset tables below.

The §2 family tables above are from the 226-feature run (12-02 23:51). The 12-03 rerun adds SAC-5 to the interaural family
and eGeMAPS-18 to the paralinguistic family. Per-feature numbers are unchanged; the full numbers are in exp/cue_atlas/rel_*.json.

**Coherence finding (Yotam 23:45):** DRR and C50 are best explained by high-band interaural coherence (magnitude-squared
coherence, 4–8 kHz: single-feature R² grouped-CV / test: DRR 0.50 / 0.47, C50 0.65 / 0.62), more than by the CDR estimates. Compare the ipd3 result,
where removing log|L| destroyed C50 (ipd3_sac C50 0.72 vs ipd16_sac 0.39): coherence may be hard for the ipd3 input
(ILD + cos/sin IPD) to compute, and it is a candidate explicit SAC cue for reverberation.

### Training-code cues and the two eGeMAPS sets as probes (§2 addition, 12-03)

SAC-5 = the 5 SAC cues exactly as ipd16_sac computes them (normalised, clamped); eGeMAPS-18 = the mono eg18 / C4 cues (sac-ssamba extract_acoustic_features, eg18_stats normalisation); eGeMAPS-88 = opensmile eGeMAPSv02 functionals. Spatial: ridge R² on grouped-by-room CV / 20-room test. Speech: logistic-regression accuracy (%) on the query set; binaural = reverberant mid of the binaural probe clips, clean = the same draw as clean mono.

| subset | n | TDOA gcv / test | T60 gcv / test | DRR gcv / test | C50 gcv / test | ABS gcv / test |
|---|---|---|---|---|---|---|
| SAC-5 | 5 | 0.92 / 0.92 | 0.48 / 0.38 | 0.55 / 0.50 | 0.76 / 0.74 | 0.39 / 0.15 |
| eGeMAPS-18 | 18 | -0.00 / -0.00 | 0.41 / 0.30 | 0.16 / 0.10 | 0.46 / 0.33 | 0.30 / 0.05 |
| eGeMAPS-88 | 88 | -0.00 / -0.00 | 0.61 / 0.52 | 0.35 / 0.31 | 0.74 / 0.69 | 0.47 / 0.17 |

| subset | SC2 binaural / clean | SID binaural / clean | ER binaural / clean |
|---|---|---|---|
| SAC-5 | 6.1 / – | 0.8 / – | 29.1 / – |
| eGeMAPS-18 | 25.0 / 27.7 | 17.2 / 14.8 | 44.3 / 46.5 |
| eGeMAPS-88 | 25.5 / 31.8 | 17.4 / 17.2 | 49.4 / 50.1 |

Chance / majority: SC2 2.9 / 2.9 %, SID 0.5 / 0.5 %, ER 25.0 / 35.4 %.

## Label-free criteria (§3)

4,000 clips of the 1× pretraining set (no downstream label read). ICC(1) from the two ~2-s halves; novelty = 1 − 5-fold held-out ridge R² from the pooled embedding of the matching reconstruction-only encoder (interaural / room → ipd16_nosac; paralinguistic / content → C2 = specobj_c2; level → ipd16_nosac for the spatial tasks, C2 for the speech tasks; Yotam 12-03 00:11); redundancy = max |r| with any other feature; **combined = max(ICC, 0) × novelty**.

| family | n | median ICC | median novelty (spatial base / speech base) | median redundancy |
|---|---|---|---|---|
| spatial-interaural | 81 | 0.84 | 0.59 / 0.59 | 0.57 |
| room | 13 | 0.21 | 0.79 / 0.79 | 0.51 |
| speaker-paralinguistic | 141 | 0.40 | 0.22 / 0.22 | 0.72 |
| content-ish | 10 | 0.23 | 0.47 / 0.47 | 0.84 |
| level-noise | 4 | 0.11 | 0.40 / 0.09 | 0.96 |

Label-free top-15 (spatial base encoders; 249 features):

| # | feature | family | ICC | novelty | redundancy (with) | combined |
|---|---|---|---|---|---|---|
| 1 | gcc_curve_+13 | interaural | 0.83 | 0.99 | 0.12 (gcc_curve_+14) | 0.824 |
| 2 | gcc_curve_+12 | interaural | 0.82 | 1.00 | 0.10 (egemaps88_slopeUV0-500_sma3nz_amean) | 0.819 |
| 3 | gcc_curve_+11 | interaural | 0.83 | 0.99 | 0.10 (egemaps88_slopeUV0-500_sma3nz_amean) | 0.818 |
| 4 | gcc_curve_-12 | interaural | 0.82 | 0.99 | 0.10 (ipd_sin_b1) | 0.817 |
| 5 | gcc_curve_-16 | interaural | 0.82 | 1.00 | 0.11 (egemaps88_slopeUV0-500_sma3nz_amean) | 0.816 |
| 6 | gcc_curve_+15 | interaural | 0.83 | 0.99 | 0.10 (gcc_curve_+16) | 0.815 |
| 7 | gcc_curve_-14 | interaural | 0.82 | 0.99 | 0.11 (egemaps88_slopeUV0-500_sma3nz_amean) | 0.813 |
| 8 | gcc_curve_-13 | interaural | 0.82 | 0.99 | 0.10 (msc_b0) | 0.813 |
| 9 | gcc_curve_+09 | interaural | 0.85 | 0.95 | 0.25 (gcc_curve_+08) | 0.812 |
| 10 | gcc_curve_-10 | interaural | 0.82 | 0.99 | 0.11 (ipd_sin_b2) | 0.812 |
| 11 | gcc_curve_-09 | interaural | 0.85 | 0.95 | 0.25 (gcc_curve_-08) | 0.811 |
| 12 | gcc_curve_+10 | interaural | 0.81 | 0.99 | 0.12 (msc_b0) | 0.810 |
| 13 | gcc_curve_-11 | interaural | 0.82 | 0.99 | 0.11 (msc_b0) | 0.809 |
| 14 | gcc_curve_-15 | interaural | 0.82 | 0.98 | 0.10 (gcc_curve_-16) | 0.809 |
| 15 | gcc_curve_+14 | interaural | 0.81 | 0.99 | 0.12 (gcc_curve_+13) | 0.805 |

Label-free top-15 (speech base encoders; 249 features):

| # | feature | family | ICC | novelty | redundancy (with) | combined |
|---|---|---|---|---|---|---|
| 1 | gcc_curve_+13 | interaural | 0.83 | 0.99 | 0.12 (gcc_curve_+14) | 0.824 |
| 2 | gcc_curve_+12 | interaural | 0.82 | 1.00 | 0.10 (egemaps88_slopeUV0-500_sma3nz_amean) | 0.819 |
| 3 | gcc_curve_+11 | interaural | 0.83 | 0.99 | 0.10 (egemaps88_slopeUV0-500_sma3nz_amean) | 0.818 |
| 4 | gcc_curve_-12 | interaural | 0.82 | 0.99 | 0.10 (ipd_sin_b1) | 0.817 |
| 5 | gcc_curve_-16 | interaural | 0.82 | 1.00 | 0.11 (egemaps88_slopeUV0-500_sma3nz_amean) | 0.816 |
| 6 | gcc_curve_+15 | interaural | 0.83 | 0.99 | 0.10 (gcc_curve_+16) | 0.815 |
| 7 | gcc_curve_-14 | interaural | 0.82 | 0.99 | 0.11 (egemaps88_slopeUV0-500_sma3nz_amean) | 0.813 |
| 8 | gcc_curve_-13 | interaural | 0.82 | 0.99 | 0.10 (msc_b0) | 0.813 |
| 9 | gcc_curve_+09 | interaural | 0.85 | 0.95 | 0.25 (gcc_curve_+08) | 0.812 |
| 10 | gcc_curve_-10 | interaural | 0.82 | 0.99 | 0.11 (ipd_sin_b2) | 0.812 |
| 11 | gcc_curve_-09 | interaural | 0.85 | 0.95 | 0.25 (gcc_curve_-08) | 0.811 |
| 12 | gcc_curve_+10 | interaural | 0.81 | 0.99 | 0.12 (msc_b0) | 0.810 |
| 13 | gcc_curve_-11 | interaural | 0.82 | 0.99 | 0.11 (msc_b0) | 0.809 |
| 14 | gcc_curve_-15 | interaural | 0.82 | 0.98 | 0.10 (gcc_curve_-16) | 0.809 |
| 15 | gcc_curve_+14 | interaural | 0.81 | 0.99 | 0.12 (gcc_curve_+13) | 0.805 |

Extra (diagnostic): WSJ0-speaker η² on the pretraining clips, top paralinguistic features: egemaps88_F0semitoneFrom27.5Hz_sma3nz_percentile20.0 0.95, egemaps88_F0semitoneFrom27.5Hz_sma3nz_amean 0.94, egemaps88_F0semitoneFrom27.5Hz_sma3nz_percentile50.0 0.94, eg18_Prosody_0 0.93, egemaps88_F0semitoneFrom27.5Hz_sma3nz_percentile80.0 0.89, ltas_b00 0.78, egemaps88_HNRdBACF_sma3nz_amean 0.72, mfcc9_mean 0.67.

## §4 verdict (rules pre-registered 12-02 23:20; primary test fixed 12-03 00:11)

- **spatial** (all 249 features; relevance = max over TDOA/T60/DRR/C50/ABS grouped-CV R²): Spearman ρ = 0.22, top-5 overlap 0 / 5 → **FAIL**. Label top-5: gcc_lag, sac5_tdoa, sac5_coherence_high, ipd_sin_b3, msc_b7; label-free top-5: gcc_curve_+13, gcc_curve_+12, gcc_curve_+11, gcc_curve_-12, gcc_curve_-16.
- **speech** (all 249 features; relevance = max over SC2/SID/ER query η²): Spearman ρ = -0.58, top-5 overlap 0 / 5 → **FAIL**. Label top-5: egemaps88_F0semitoneFrom27.5Hz_sma3nz_percentile20.0, egemaps88_F0semitoneFrom27.5Hz_sma3nz_amean, eg18_Prosody_0, egemaps88_F0semitoneFrom27.5Hz_sma3nz_percentile50.0, egemaps88_F0semitoneFrom27.5Hz_sma3nz_percentile80.0; label-free top-5: gcc_curve_+13, gcc_curve_+12, gcc_curve_+11, gcc_curve_-12, gcc_curve_-16.

**Verdict: FAILS** (WORKS = both task families pass, PARTIAL = one, FAILS = none).

Per-feature-family grid (context only): ρ / top-5 overlap (n).

| task family | interaural | room | paraling. | content | level |
|---|---|---|---|---|---|
| spatial | -0.60 / 0 (81) | 0.55 / 3 (13) | 0.21 / 0 (141) | 0.48 / 4 (10) | 0.74 / 4 (4) |
| speech | -0.07 / 0 (81) | -0.14 / 2 (13) | -0.12 / 0 (141) | -0.16 / 2 (10) | -0.95 / 4 (4) |

### Per task: oracle top-10 (label relevance) vs label-free top-10

Oracle = ranking by this task's label relevance (spatial: grouped-by-room CV R² of a 1-D fit; speech: query η²). Label-free = combined score of the task's family (same list for all tasks of a family). "LF rank" = label-free rank of the oracle feature; "oracle rank" = this task's rank of the label-free feature. Ranks are out of the features scored for both.

**TDOA** (249 features)

| # | oracle feature | family | gcv R² | LF rank | label-free feature | family | score | oracle rank |
|---|---|---|---|---|---|---|---|---|
| 1 | gcc_lag | interaural | 0.919 | 58 | gcc_curve_+13 | interaural | 0.824 | 45 |
| 2 | sac5_tdoa | interaural | 0.917 | 57 | gcc_curve_+12 | interaural | 0.819 | 197 |
| 3 | ipd_sin_b3 | interaural | 0.660 | 53 | gcc_curve_+11 | interaural | 0.818 | 39 |
| 4 | ipd_sin_b2 | interaural | 0.599 | 55 | gcc_curve_-12 | interaural | 0.817 | 57 |
| 5 | ipd_sin_b1 | interaural | 0.544 | 48 | gcc_curve_-16 | interaural | 0.816 | 131 |
| 6 | ipd_sin_b4 | interaural | 0.441 | 52 | gcc_curve_+15 | interaural | 0.815 | 35 |
| 7 | ipd_sin_b0 | interaural | 0.388 | 37 | gcc_curve_-14 | interaural | 0.813 | 234 |
| 8 | gcc_curve_-03 | interaural | 0.080 | 42 | gcc_curve_-13 | interaural | 0.813 | 142 |
| 9 | gcc_curve_-02 | interaural | 0.074 | 62 | gcc_curve_+09 | interaural | 0.812 | 28 |
| 10 | gcc_curve_+05 | interaural | 0.072 | 27 | gcc_curve_-10 | interaural | 0.812 | 36 |

**T60** (249 features)

| # | oracle feature | family | gcv R² | LF rank | label-free feature | family | score | oracle rank |
|---|---|---|---|---|---|---|---|---|
| 1 | n_free_decays | room | 0.534 | 75 | gcc_curve_+13 | interaural | 0.824 | 207 |
| 2 | sac5_coherence_high | interaural | 0.380 | 152 | gcc_curve_+12 | interaural | 0.819 | 191 |
| 3 | msc_b7 | interaural | 0.301 | 107 | gcc_curve_+11 | interaural | 0.818 | 127 |
| 4 | decay_slope_4000 | room | 0.275 | 116 | gcc_curve_-12 | interaural | 0.817 | 171 |
| 5 | msc_b6 | interaural | 0.265 | 71 | gcc_curve_-16 | interaural | 0.816 | 173 |
| 6 | mod_16_64 | content | 0.244 | 73 | gcc_curve_+15 | interaural | 0.815 | 190 |
| 7 | egemaps88_loudness_sma3_meanFallingSlope | paraling. | 0.200 | 124 | gcc_curve_-14 | interaural | 0.813 | 189 |
| 8 | mfcc1_std | paraling. | 0.199 | 149 | gcc_curve_-13 | interaural | 0.813 | 200 |
| 9 | egemaps88_loudness_sma3_percentile50.0 | paraling. | 0.145 | 225 | gcc_curve_+09 | interaural | 0.812 | 160 |
| 10 | eg18_Voice_Quality_1 | paraling. | 0.136 | 185 | gcc_curve_-10 | interaural | 0.812 | 141 |

**DRR** (249 features)

| # | oracle feature | family | gcv R² | LF rank | label-free feature | family | score | oracle rank |
|---|---|---|---|---|---|---|---|---|
| 1 | sac5_coherence_high | interaural | 0.527 | 152 | gcc_curve_+13 | interaural | 0.824 | 192 |
| 2 | msc_b7 | interaural | 0.504 | 107 | gcc_curve_+12 | interaural | 0.819 | 248 |
| 3 | msc_b6 | interaural | 0.432 | 71 | gcc_curve_+11 | interaural | 0.818 | 108 |
| 4 | gcc_peak | interaural | 0.295 | 177 | gcc_curve_-12 | interaural | 0.817 | 121 |
| 5 | sac5_gcc_phat_max | interaural | 0.287 | 175 | gcc_curve_-16 | interaural | 0.816 | 149 |
| 6 | cdr_b3 | room | 0.200 | 110 | gcc_curve_+15 | interaural | 0.815 | 105 |
| 7 | ipd_cvar_b6 | interaural | 0.189 | 59 | gcc_curve_-14 | interaural | 0.813 | 97 |
| 8 | ipd_cvar_b7 | interaural | 0.187 | 61 | gcc_curve_-13 | interaural | 0.813 | 143 |
| 9 | msc_b5 | interaural | 0.172 | 87 | gcc_curve_+09 | interaural | 0.812 | 160 |
| 10 | n_free_decays | room | 0.137 | 75 | gcc_curve_-10 | interaural | 0.812 | 103 |

**C50** (249 features)

| # | oracle feature | family | gcv R² | LF rank | label-free feature | family | score | oracle rank |
|---|---|---|---|---|---|---|---|---|
| 1 | sac5_coherence_high | interaural | 0.703 | 152 | gcc_curve_+13 | interaural | 0.824 | 204 |
| 2 | msc_b7 | interaural | 0.649 | 107 | gcc_curve_+12 | interaural | 0.819 | 199 |
| 3 | msc_b6 | interaural | 0.560 | 71 | gcc_curve_+11 | interaural | 0.818 | 123 |
| 4 | n_free_decays | room | 0.543 | 75 | gcc_curve_-12 | interaural | 0.817 | 141 |
| 5 | decay_slope_4000 | room | 0.396 | 116 | gcc_curve_-16 | interaural | 0.816 | 161 |
| 6 | egemaps88_loudness_sma3_meanFallingSlope | paraling. | 0.274 | 124 | gcc_curve_+15 | interaural | 0.815 | 133 |
| 7 | cdr_b3 | room | 0.240 | 110 | gcc_curve_-14 | interaural | 0.813 | 132 |
| 8 | mod_16_64 | content | 0.236 | 73 | gcc_curve_-13 | interaural | 0.813 | 189 |
| 9 | gcc_peak | interaural | 0.224 | 177 | gcc_curve_+09 | interaural | 0.812 | 213 |
| 10 | sac5_gcc_phat_max | interaural | 0.216 | 175 | gcc_curve_-10 | interaural | 0.812 | 117 |

**ABS** (249 features)

| # | oracle feature | family | gcv R² | LF rank | label-free feature | family | score | oracle rank |
|---|---|---|---|---|---|---|---|---|
| 1 | n_free_decays | room | 0.401 | 75 | gcc_curve_+13 | interaural | 0.824 | 211 |
| 2 | sac5_coherence_high | interaural | 0.360 | 152 | gcc_curve_+12 | interaural | 0.819 | 141 |
| 3 | msc_b7 | interaural | 0.287 | 107 | gcc_curve_+11 | interaural | 0.818 | 132 |
| 4 | msc_b6 | interaural | 0.273 | 71 | gcc_curve_-12 | interaural | 0.817 | 159 |
| 5 | decay_slope_4000 | room | 0.234 | 116 | gcc_curve_-16 | interaural | 0.816 | 142 |
| 6 | mod_16_64 | content | 0.174 | 73 | gcc_curve_+15 | interaural | 0.815 | 166 |
| 7 | egemaps88_loudness_sma3_meanFallingSlope | paraling. | 0.154 | 124 | gcc_curve_-14 | interaural | 0.813 | 138 |
| 8 | mfcc1_std | paraling. | 0.149 | 149 | gcc_curve_-13 | interaural | 0.813 | 150 |
| 9 | gcc_peak | interaural | 0.108 | 177 | gcc_curve_+09 | interaural | 0.812 | 201 |
| 10 | sac5_gcc_phat_max | interaural | 0.107 | 175 | gcc_curve_-10 | interaural | 0.812 | 123 |

**SC2** (249 features)

| # | oracle feature | family | η² | LF rank | label-free feature | family | score | oracle rank |
|---|---|---|---|---|---|---|---|---|
| 1 | ltas_b07 | paraling. | 0.527 | 161 | gcc_curve_+13 | interaural | 0.824 | 213 |
| 2 | eg18_Vocal_Tract_1 | paraling. | 0.497 | 198 | gcc_curve_+12 | interaural | 0.819 | 207 |
| 3 | eg18_Scene_0 | paraling. | 0.451 | 226 | gcc_curve_+11 | interaural | 0.818 | 241 |
| 4 | ltas_b08 | paraling. | 0.430 | 158 | gcc_curve_-12 | interaural | 0.817 | 205 |
| 5 | egemaps88_mfcc3V_sma3nz_amean | paraling. | 0.418 | 195 | gcc_curve_-16 | interaural | 0.816 | 206 |
| 6 | eg18_Timbre_2 | paraling. | 0.416 | 222 | gcc_curve_+15 | interaural | 0.815 | 231 |
| 7 | ltas_b14 | paraling. | 0.394 | 193 | gcc_curve_-14 | interaural | 0.813 | 228 |
| 8 | ltas_b06 | paraling. | 0.363 | 126 | gcc_curve_-13 | interaural | 0.813 | 154 |
| 9 | ltas_b09 | paraling. | 0.353 | 151 | gcc_curve_+09 | interaural | 0.812 | 210 |
| 10 | mfcc6_mean | paraling. | 0.352 | 217 | gcc_curve_-10 | interaural | 0.812 | 142 |

**SID** (249 features)

| # | oracle feature | family | η² | LF rank | label-free feature | family | score | oracle rank |
|---|---|---|---|---|---|---|---|---|
| 1 | egemaps88_F0semitoneFrom27.5Hz_sma3nz_percentile20.0 | paraling. | 0.890 | 202 | gcc_curve_+13 | interaural | 0.824 | 164 |
| 2 | egemaps88_F0semitoneFrom27.5Hz_sma3nz_amean | paraling. | 0.875 | 214 | gcc_curve_+12 | interaural | 0.819 | 193 |
| 3 | eg18_Prosody_0 | paraling. | 0.869 | 205 | gcc_curve_+11 | interaural | 0.818 | 174 |
| 4 | egemaps88_F0semitoneFrom27.5Hz_sma3nz_percentile50.0 | paraling. | 0.861 | 206 | gcc_curve_-12 | interaural | 0.817 | 202 |
| 5 | egemaps88_F0semitoneFrom27.5Hz_sma3nz_percentile80.0 | paraling. | 0.800 | 185 | gcc_curve_-16 | interaural | 0.816 | 248 |
| 6 | egemaps88_hammarbergIndexV_sma3nz_amean | paraling. | 0.745 | 171 | gcc_curve_+15 | interaural | 0.815 | 227 |
| 7 | egemaps88_HNRdBACF_sma3nz_amean | paraling. | 0.742 | 148 | gcc_curve_-14 | interaural | 0.813 | 203 |
| 8 | egemaps88_F3amplitudeLogRelF0_sma3nz_stddevNorm | paraling. | 0.739 | 142 | gcc_curve_-13 | interaural | 0.813 | 205 |
| 9 | eg18_Timbre_1 | paraling. | 0.731 | 213 | gcc_curve_+09 | interaural | 0.812 | 184 |
| 10 | egemaps88_F2amplitudeLogRelF0_sma3nz_stddevNorm | paraling. | 0.731 | 146 | gcc_curve_-10 | interaural | 0.812 | 234 |

**ER** (249 features)

| # | oracle feature | family | η² | LF rank | label-free feature | family | score | oracle rank |
|---|---|---|---|---|---|---|---|---|
| 1 | mfcc2_std | paraling. | 0.358 | 129 | gcc_curve_+13 | interaural | 0.824 | 172 |
| 2 | egemaps88_slopeV0-500_sma3nz_amean | paraling. | 0.329 | 179 | gcc_curve_+12 | interaural | 0.819 | 178 |
| 3 | eg18_Prosody_0 | paraling. | 0.325 | 205 | gcc_curve_+11 | interaural | 0.818 | 218 |
| 4 | egemaps88_slopeUV0-500_sma3nz_amean | paraling. | 0.320 | 136 | gcc_curve_-12 | interaural | 0.817 | 132 |
| 5 | mfcc4_std | paraling. | 0.301 | 112 | gcc_curve_-16 | interaural | 0.816 | 194 |
| 6 | ltas_b00 | paraling. | 0.298 | 190 | gcc_curve_+15 | interaural | 0.815 | 191 |
| 7 | mfcc5_std | paraling. | 0.295 | 120 | gcc_curve_-14 | interaural | 0.813 | 241 |
| 8 | dyn_range_db | level | 0.290 | 249 | gcc_curve_-13 | interaural | 0.813 | 161 |
| 9 | mfcc0_std | paraling. | 0.284 | 243 | gcc_curve_+09 | interaural | 0.812 | 155 |
| 10 | mfcc7_std | paraling. | 0.257 | 98 | gcc_curve_-10 | interaural | 0.812 | 226 |

### Where SAC-5 and eGeMAPS-18 land

Spatial tasks (rank out of ~249; LF = label-free rank under the spatial base encoders):

| cue | LF rank | TDOA rank | T60 rank | DRR rank | C50 rank | ABS rank |
|---|---|---|---|---|---|---|
| sac5_coherence_high | 152 | 53 | 2 | 1 | 1 | 2 |
| sac5_coherence_low | 66 | 43 | 97 | 18 | 44 | 48 |
| sac5_coherence_mid | 182 | 120 | 37 | 14 | 27 | 30 |
| sac5_gcc_phat_max | 175 | 56 | 33 | 5 | 10 | 10 |
| sac5_tdoa | 57 | 2 | 177 | 109 | 148 | 175 |
| eg18_Prosody_0 | 207 | 106 | 150 | 198 | 170 | 146 |
| eg18_Prosody_1 | 74 | 162 | 110 | 112 | 107 | 112 |
| eg18_Prosody_2 | 102 | 139 | 182 | 133 | 192 | 197 |
| eg18_Scene_0 | 226 | 218 | 219 | 228 | 225 | 188 |
| eg18_Scene_1 | 91 | 240 | 161 | 197 | 194 | 198 |
| eg18_Scene_2 | 83 | 144 | 17 | 39 | 26 | 22 |
| eg18_Timbre_0 | 212 | 192 | 58 | 72 | 63 | 53 |
| eg18_Timbre_1 | 215 | 69 | 159 | 137 | 190 | 195 |
| eg18_Timbre_2 | 224 | 92 | 75 | 94 | 85 | 77 |
| eg18_Timbre_3 | 214 | 102 | 223 | 231 | 221 | 212 |
| eg18_Vocal_Tract_0 | 142 | 165 | 89 | 106 | 100 | 104 |
| eg18_Vocal_Tract_1 | 200 | 167 | 246 | 226 | 247 | 229 |
| eg18_Vocal_Tract_2 | 158 | 185 | 102 | 110 | 118 | 120 |
| eg18_Vocal_Tract_3 | 130 | 41 | 62 | 82 | 73 | 66 |
| eg18_Vocal_Tract_4 | 168 | 225 | 64 | 80 | 76 | 74 |
| eg18_Vocal_Tract_5 | 121 | 207 | 74 | 95 | 90 | 81 |
| eg18_Voice_Quality_0 | 135 | 97 | 24 | 49 | 30 | 28 |
| eg18_Voice_Quality_1 | 185 | 111 | 10 | 31 | 17 | 14 |

Speech tasks (rank out of ~249; LF = label-free rank under the speech base encoders):

| cue | LF rank | SC2 rank | SID rank | ER rank |
|---|---|---|---|---|
| sac5_coherence_high | 150 | 28 | 148 | 145 |
| sac5_coherence_low | 66 | 201 | 232 | 247 |
| sac5_coherence_mid | 180 | 169 | 188 | 208 |
| sac5_gcc_phat_max | 173 | 170 | 194 | 122 |
| sac5_tdoa | 57 | 224 | 195 | 192 |
| eg18_Prosody_0 | 205 | 114 | 3 | 3 |
| eg18_Prosody_1 | 74 | 111 | 66 | 136 |
| eg18_Prosody_2 | 100 | 97 | 76 | 65 |
| eg18_Scene_0 | 226 | 3 | 68 | 80 |
| eg18_Scene_1 | 91 | 87 | 65 | 162 |
| eg18_Scene_2 | 83 | 42 | 111 | 109 |
| eg18_Timbre_0 | 210 | 12 | 46 | 28 |
| eg18_Timbre_1 | 213 | 35 | 9 | 14 |
| eg18_Timbre_2 | 222 | 6 | 38 | 71 |
| eg18_Timbre_3 | 212 | 29 | 21 | 19 |
| eg18_Vocal_Tract_0 | 140 | 27 | 17 | 77 |
| eg18_Vocal_Tract_1 | 198 | 2 | 55 | 141 |
| eg18_Vocal_Tract_2 | 156 | 54 | 67 | 152 |
| eg18_Vocal_Tract_3 | 128 | 33 | 52 | 142 |
| eg18_Vocal_Tract_4 | 166 | 19 | 84 | 133 |
| eg18_Vocal_Tract_5 | 119 | 39 | 45 | 118 |
| eg18_Voice_Quality_0 | 133 | 74 | 79 | 116 |
| eg18_Voice_Quality_1 | 183 | 78 | 123 | 150 |

## Takeaways

1. **The pre-registered label-free score fails.** ICC × novelty doesn't recover the label-relevant features for either task family.
   Spatial: ρ = 0.22, top-5 overlap 0/5. Speech: ρ = −0.58, 0/5.
2. **Spatial: the score rewards stable structure that the encoder ignores, whether or not it matters.** Its top 15 are all GCC-PHAT
   curve values at lags ±9–16 samples. That is outside the physical range for most clips: median mic spacing 0.106 m gives
   |TDOA| ≤ ~5 samples, and the p95 spacing of 0.19 m gives ~9. These values are stable within a clip (ICC ≈ 0.82) and
   invisible to ipd16_nosac (R² ≈ 0.01), but they carry almost no label information (TDOA oracle ranks 28–248). Over all
   features, spatial relevance vs novelty has ρ = 0.00, and vs ICC ρ = 0.13.
3. **Speech: novelty points the wrong way.** The speech-relevant features are the ones the reconstruction-only encoder already
   encodes: relevance vs novelty ρ = −0.61. Example: F0 mean (eg18_Prosody_0) has R² 0.96 from C2's pooled embedding and is
   #3 for SID and ER. The diagnostic WSJ0-speaker η² on the pretraining clips tracks speech relevance closely (ρ = 0.91).
   It uses pretraining speaker metadata, so it is not label-free under the 23:20 rule; reported only.
4. **The current cues are strong on the oracle side and weak on the label-free side.**
   - sac5_coherence_high ranks #1 for DRR and C50 and #2 for T60 and ABS; sac5_tdoa ranks #2 for TDOA. Their label-free ranks
     are 57–182 of 249.
   - eGeMAPS-18 F0 mean ranks #3 for SID and ER; Vocal_Tract_1 and Scene_0 rank #2 and #3 for SC2. Their label-free ranks
     are 74–226.
   - So the label-free score would not have chosen either cue set.
5. **Clean vs binaural, and family leakage.**
   - eGeMAPS-88 loses ~6 points SC2 in reverberation (31.8 clean vs 25.5 binaural), with SID and ER within 1 point.
   - eGeMAPS-18 SID is higher on binaural (17.2) than clean (14.8). Its stats come from reverberant clips, and on clean audio
     some dimensions clamp often, e.g. one dimension 59 % on IEMOCAP.
   - SAC-5 carries no speech information: SC2 6.1, SID 0.8, ER 29.1 (ER majority 35.4).
   - The paralinguistic features are not room-invariant: eGeMAPS-88 alone reaches grouped-CV R² 0.61 on T60 and 0.74 on C50.

Nothing is changed or trained from this (23:20 rule). Yotam decides the next steps.

## Incremental relevance vs SAC's per-task gain (Yotam 2026-12-03 08:43, pre-registered; readout rule 08:48) — **PARTIAL**

Does "relevant AND not already learned" predict where SAC helps? ΔR²(task) = R²(label | base embedding ⊕ training cues) − R²(label | base
embedding). Spatial: base = ipd16_nosac, cues = SAC-5 as trained, 4,000 spatial-train clips (250 rooms), grouped-by-room 5-fold CV, ridge
with inner-CV α, both blocks standardised. Speech: base = C2, cues = eGeMAPS-18 as trained, binaural SC2 / SID / ER draws (fit on ref,
score on query), logistic regression with C by CV. PRIMARY base embedding = each probe's own readout: the spatial probes' token='all'
mean (identical to mean pooling), the SC2 mean, and the 8-row concatenation for SID / ER. Mean pooling is the secondary readout.
Code: SAC-SAR-SSL scripts/cue_atlas/{embeddings_probe,incremental}.py; jobs 23887891 → 23887894.

| task | R² base (ipd16_nosac) | R² base ⊕ SAC-5 | **ΔR²** | SAC-5 alone | Δ coherence_low | Δ coherence_mid | Δ coherence_high | Δ gcc_phat_max | Δ tdoa | observed SAC gain |
|---|---|---|---|---|---|---|---|---|---|---|
| TDOA | 0.677 | 0.918 | **+0.241** | 0.917 | -0.000 | +0.000 | +0.001 | -0.000 | +0.241 | MAE -46 % |
| T60 | 0.951 | 0.952 | **+0.000** | 0.480 | +0.000 | +0.000 | -0.000 | -0.000 | -0.000 | MAE -8 % |
| DRR | 0.747 | 0.751 | **+0.004** | 0.552 | +0.000 | +0.000 | -0.000 | +0.003 | +0.000 | MAE +1 % |
| C50 | 0.956 | 0.957 | **+0.001** | 0.760 | +0.000 | +0.001 | +0.000 | +0.000 | -0.000 | MAE -7 % |
| ABS | 0.687 | 0.690 | **+0.003** | 0.390 | +0.001 | +0.001 | -0.000 | +0.002 | -0.000 | MAE +2 % |

| task | readout | acc base (C2) | acc base ⊕ eGeMAPS-18 | **Δacc (pts)** | Δ balanced acc | Δ Prosody | Δ Vocal_Tract | Δ Timbre | Δ Voice_Quality | Δ Scene |
|---|---|---|---|---|---|---|---|---|---|---|
| SC2 | mean (768-d), PRIMARY | 29.2 | 32.6 | **+3.3** | +3.3 | +0.2 | +1.2 | +1.0 | +0.3 | +0.7 |
| SID | rowcat (6144-d), PRIMARY | 40.0 | 39.2 | **-0.8** | -0.8 | +0.0 | -0.8 | -0.1 | -0.2 | -0.6 |
| SID | mean (768-d), secondary | 33.9 | 36.1 | +2.2 | +2.2 | +0.8 | +0.6 | -0.1 | -0.1 | +0.2 |
| ER | rowcat (6144-d), PRIMARY | 51.7 | 51.6 | **-0.1** | -0.0 | +0.1 | -0.1 | -0.1 | +0.1 | +0.0 |
| ER | mean (768-d), secondary | 52.3 | 51.9 | -0.4 | -0.6 | -0.6 | +0.1 | +0.0 | -0.3 | -0.5 |

Novelty under ipd16_nosac (pretraining clips; 1 − held-out R²): gcc_lag 0.35 (R² 0.65), sac5_coherence_high 0.11 (R² 0.89), sac5_tdoa 0.35 (R² 0.65).

Spatial readout: the spatial probes' own readout (token='all' mean over all real patches of the single 65,792-sample window) IS the mean pooling, so primary = secondary there.

(a) ΔR² order: TDOA +0.241 > DRR +0.004 > ABS +0.003 > C50 +0.001 > T60 +0.000 → PASS; (b) Δacc ≤ 1.5 on all three → FAIL. **Verdict: PARTIAL.** Context: Spearman(ΔR², SAC gain) over the 5 spatial tasks = +0.10 (n = 5).

**Reading.**
- **TDOA:** the whole spatial increment sits in one cue. sac5_tdoa lifts R² from 0.68 to 0.92, and every other SAC-5 cue adds ≤ 0.003. This fits
  SAC's large TDOA gain (MAE −46 %).
- **Room tasks:** the base embedding is already near ceiling for T60 and C50 (R² 0.95). SAC-5 adds ≤ 0.004 linearly on T60 / DRR / C50 / ABS, yet
  SAC still cut T60 and C50 MAE by 7–8 %. Those gains are not explained by linearly new information; Spearman(ΔR², gain) is only +0.10 (n = 5,
  context only).
- **Speech (b) fails on SC2:** eGeMAPS-18 adds +3.3 points over C2's mean readout. SID (−0.8, row-concat readout) and ER (−0.1) pass. On the
  secondary mean readout, SID would gain +2.2, so the speech result depends on the readout.
- **EXPLORATORY, not part of the verdict:** the pre-registered (b) compares against C4p vs C4 ≈ 0. The spectral SAC gain itself is C4 vs C2,
  which is +3.8 SC2 / +3.7 SID / +1.4 ER on 2-seed means. Against that, the ΔSC2 of +3.3 lines up, while SID (−0.8) and ER (−0.1) do not.
