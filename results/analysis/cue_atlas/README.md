# Cue atlas (Yotam 2026-12-02 23:20; additions 23:37, 23:45)

Diagnostic study, CPU only, no training. Which clip-level features carry downstream-label information (§2, labels used
for DIAGNOSIS only), and whether a LABEL-FREE score on the pretraining data alone (§3: ICC × novelty) finds the same
features (§4, pre-registered: WORKS = Spearman ρ ≥ 0.5 AND ≥ 3 of the label-based top-5 in the label-free top-5, in both
the spatial and speech task families; PARTIAL = one family; else FAILS). No cue set is changed from this.

Code: `SAC-SAR-SSL/scripts/cue_atlas/` (features.py: every feature's method and parameters; extract.py: clip sets;
label_relevance.py: §2). Features: `/scratch200/yotams2/SAC-SAR-SSL/exp/cue_atlas/feats_*.npz`.

## Features (§1) — status: spatial probe sets done; speech / mono / 1× running
226 hand-crafted features per binaural clip in 5 families: spatial-interaural (76: GCC-PHAT lag / peak / ±1 ms curve,
per-band ILD, IPD circular mean + variance, magnitude-squared coherence, 80-ms IACC), room (13: CDR per band,
free-decay slopes and T60, early/late proxy, tail flatness, number of free decays), speaker-paralinguistic (123:
eGeMAPS-88 via opensmile, MFCC 13 mean / std, LTAS 16 bands), content-ish (10: modulation spectrum, voicing / rhythm
rates), level-noise (4: RMS, dynamic range, WADA-SNR, eGeMAPS equivalent level). Plus the training cues (SAC-5,
eGeMAPS-18; to add). Left out: SRMR (no installable standard implementation; Yotam 23:37), a standard blind T60 (none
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
/ ER 19.4 / 13.0 / 51.3, C2 (2-seed) 28.4 / 38.6 / 53.1. eGeMAPS-88 alone and eGeMAPS-18 (training code): to come.

**Coherence finding (Yotam 23:45):** DRR and C50 are best explained by high-band interaural coherence (magnitude-squared
coherence, 4–8 kHz: single-feature R² grouped-CV / test: DRR 0.50 / 0.47, C50 0.65 / 0.62), more than by the CDR estimates. Compare the ipd3 result,
where removing log|L| destroyed C50 (ipd3_sac C50 0.72 vs ipd16_sac 0.39): coherence may be hard for the ipd3 input
(ILD + cos/sin IPD) to compute, and it is a candidate explicit SAC cue for reverberation.

## Label-free criteria (§3), comparison (§4), takeaways — to come
