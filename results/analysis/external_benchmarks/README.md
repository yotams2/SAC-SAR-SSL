# External spatial benchmarks: BMLD and SARL

Requested by Yotam on 2026-12-07 at 14:55. Plan and predictions are pre-registered in decisions.md (2026-12-07 15:05).
**Status:**
- 15:05: feasibility done.
- 15:15: Yotam's decisions (decisions.md).
  - **BMLD GO.** It runs eval-only and overrides the 12-07 "no new launches" rule, for BMLD only.
  - **SARL DEFERRED, not dropped.** Nothing is downloaded. The clone and the protocol notes below are kept.

## 1. BMLD (arXiv 2606.14820, Chen, Yu & He, June 2026, CC BY 4.0)

**What is available.** The paper only: no code, data or GitHub link.
The stimuli are synthetic, so they can be regenerated locally (0 GB).
The paper also has an ecological part (LibriSpeech through the AIR BRIRs); that part is not planned here.

**Metric (paper Eq. 1).**
For each trial they build three conditions that share one bit-exact diotic noise masker:
- N0: the noise alone.
- S0N0: the noise plus a tone that is in phase at both ears.
- SπN0: the noise plus a tone that is phase-inverted at one ear.

The score is ΔBMLD = 20 log10(‖Z(SπN0) − Z(N0)‖ / ‖Z(S0N0) − Z(N0)‖). Here Z is the frozen final-layer embedding, global-average-pooled.
Their statistics are a sign-flip permutation test, a bootstrap CI and BH-FDR at q = 0.05.
The analytic EC model gives +15.7 dB.

**Their setup.**
- Inputs are resampled to 16 kHz, each channel normalised to unit variance.
- Tones at 125 Hz to 4 kHz.
- 100 seeds per cell (40 for the mono controls).

**Their numbers (Table 1: 500 Hz, at SNR −14 / −4 / 0 dB).**

| Model | −14 dB | −4 dB | 0 dB |
|---|---|---|---|
| EC (analytic) | +15.7 | +15.7 | +15.7 |
| Spatial-AST | +6.8 | +1.0 | −0.0 |
| DSpAST | +7.0 | +1.5 | +0.9 |
| EnCodec | +7.0 | +5.8 | +0.2 |
| GRAM-T | +2.1 | +0.5 | +0.3 |
| WavJEPA | +0.5 | +0.1 | +0.1 |
| Mono SSL ×4 | 0.0 | 0.0 | 0.0 |

Other findings in the paper:
- GRAM-T's BMLD is frequency-flat and arises only below −20 dB SNR.
- Ablations (high-pass filtering, mel-ILD nulling and a 50 Hz vocoder) point to "envelope textures", not phase, for GRAM-T.

**Not specified in the paper, so fixed by us (deviations).**
- **Duration:** 4.112 s, our pretraining window.
- **Masker:** broadband white noise.
- **SNR:** defined as tone power over broadband noise power.
- **Ramps:** 10 ms on the tone.
- **SNR grid:** −30 to 0 dB, which adds the sub −20 dB region from their Fig. 1b.
- **GRAM variant:** the paper does not say which. Both are run:
  - binaural-time: likely theirs, and the sanity check;
  - binaural-frame: our reference.

**Model-specific deviations.**
- ipd16 sees 16 kHz input directly.
- GRAM-T goes through our wrapper: 16 → 32 kHz, one joint RMS gain (−14 dBFS) applied after the paper's per-channel unit variance.
- ipd16's input contains cos/sin IPD explicitly, so a random-init ipd16 is added as context.

**Readiness.** The code is written (SAC-SAR-SSL `scripts/external_benchmarks/bmld.py`, `bmld_stats.py`, `bmld.sbatch`) and passes static checks only. It has not been run. Estimated cost ≈ 1 GPU-h.
GRAM-T binaural-time must first be fetched into `/scratch200/yotams2/hf` (446 MB).

## 2. SARL (arXiv 2606.05544, Chen, Ding, Roman & Bello, NYU, Interspeech 2026; github.com/chuyangchencd/SARL, MIT)

**Repo.** Cloned to `/scratch200/yotams2/external_benchmarks/src/sarl` (commit 8476751, 37 KB). Nothing was put in home, which is at 1.9 / 2 GB.

**Tasks and metrics.**

| Family | Task | Labels | Metric |
|---|---|---|---|
| Source | azimuth | 36 circular bins, R = 180° | 1 − MAE/R |
| Source | elevation | 12 bins, −60° to 60° | 1 − MAE/R |
| Source | distance | 20 bins, 0.5 to 2.5 m | 1 − MAE/R |
| Source | class | 7 classes | macro-F1 |
| Room | RT60 | 29 bins, 0.1 to 3 s | 1 − MAE/R |
| Room | volume | 5 log bins, 60 to 2,500 m³ | macro-F1 |
| Room | shape | 4 classes | macro-F1 |

- They also report a baseline-normalised aggregate.
- Sensitivity analysis: cosine-based Δ between scene pairs that differ only in source factors, or only in room factors, normalised by the random-pair similarity.

**Audio.**
- Formats: mic (4-channel tetrahedral, downmixed to stereo), binaural (2-channel, HRTF) and FOA.
- Clips: 10 s at 24 kHz, sources at −24 dBFS.
- Source RIRs come from AudibleLight on Gibson meshes; room RIRs from PyRoomAcoustics.
- RIR splits are 12,000 / 3,600 / 3,600, with rooms disjoint across splits.
- Scenes are rendered on the fly: 15,000 / 3,000 / 3,000 per epoch, with optional TAU-SNoise ambient.

**Their probe.**
- Linear head with AdamW at 1e-4, cosine schedule, 20 epochs, batch 32.
- Gaussian soft labels (σ = 2 bins); each head keeps its best-validation epoch.
- 3 seeds.

**Models they report.** A-MAE, SELD-S, EnCodec, SR-VAE, BANC, GRAM-B, S-AST, SFD, W-JEPA, AVSA, EINv2, SELD-F and GRAM-F.
The numbers appear in figures only (Fig. 1–3), with no tables. A baseline reproduction can therefore only be compared against values read off the bars.

**Data size (binaural only).**

| Part | Size |
|---|---|
| HF RIRs (source + room, 3 splits) | 12.8 GB (all formats: 64.5 GB) |
| MUSAN | 11.1 GB |
| UrbanSound8K | 6.0 GB |
| ESC-50 | 0.6 GB |
| TAU-SNoise (optional ambient) | 6.6 GB |
| FABIAN HRTF | small |

That is ≈ 37 GB to download. The built source pool (28,000 × 10 s × 24 kHz) is ≈ 13 GB as int16.
Kept data would be ≈ 26 GB. /scratch200 has 68 GB free and the guard is at 60 GB, so it **does not fit on scratch as is**.

**Compute.** The official loop runs the backbone on newly rendered scenes at every step of every epoch. That is ≈ 360k forward passes of 10-s clips per family, per seed and per model, which is infeasible for eval-only.
The required deviation is to cache embeddings for one fixed scene set: 21k passes per family per model, ≈ 0.5–1 GPU-h per model.

**Implementation estimate ≈ 6–8 h:**
- backbone wrappers in their interface;
- data builds;
- an embedding cache plus a probe on cached features;
- reproduction of GRAM-B.

That is over the 4 h threshold.

**Intended approach, if SARL is resumed (Yotam 15:15).** One job per family on a node-local disk:
1. Download.
2. Build.
3. Embed with all models.
4. Delete everything.

This keeps only the embeddings, ≈ 1–2 GB. The node's local disk size still needs checking.

**Planned deviations if SARL goes ahead.**
- Cached embeddings for fixed scenes (epoch-0 scenes, their seeds).
- Resampling 24 → 16 kHz.
- Ours: the mean over 4.112-s windows.
- GRAM-B treated as gramt-binaural-time.
- No ambient if TAU-SNoise is skipped.

## Predictions (pre-registered, see decisions.md 2026-12-07 15:05)

| ID | Prediction | Result |
|---|---|---|
| P-B1 | BMLD: SAC > no-SAC at matched data (1× and 2×) | **INCONCLUSIVE** (1× −2.4, 2× +3.9; single seed) |
| P-B2 | BMLD: ipd16_sac, ipd16_sac_2x > GRAM-T binaural-frame | **CONFIRMED** (+5.6 / +6.4), but random-init ipd16 is +11.9: an input effect |
| P-S1 | SARL azimuth and distance: SAC improves error ≥ 10 % (or ≥ +3 pts) over no-SAC | deferred (SARL not run) |
| P-S2 | SARL azimuth: ours (SAC) beats GRAM-T | deferred (SARL not run) |
| P-S3 | SARL elevation, RT60, volume, shape: no SAC effect (±5 %) | deferred (SARL not run) |
| P-S4 | SARL class: no SAC effect; GRAM-T best | deferred (SARL not run) |

## Results: BMLD (full run 2026-12-07 19:42; jobs 23956852–58, PinnaNet 23958784, stats 23956859)

BMLD in dB, computed by the pre-registered protocol (decisions 15:05) with 100 trials per cell.
- **Primary score:** the mean over the 6 frequencies at −14 dB SNR. CIs are bootstraps over trials only.
- **Single seed:** every encoder is one pretraining seed, so the CIs do not cover seed-to-seed variation.

| Model | Primary (−14 dB, 6 f) | 95 % CI | 500 Hz −14 / −4 / 0 | Mean over f at −30 / −20 / −10 / 0 dB | Significant cells |
|---|---|---|---|---|---|
| ipd16_nosac | +11.14 | 11.09–11.20 | +9.2 / +3.4 / +2.7 | +15.0 / +15.7 / +7.7 / +3.0 | 42 / 42 |
| ipd16_sac | +8.71 | 8.66–8.77 | +12.0 / +6.8 / +5.4 | +14.8 / +13.5 / +5.8 / +2.7 | 42 / 42 |
| ipd16_nosac_2x | +5.52 | 5.45–5.59 | +2.4 / +0.8 / +0.8 | +14.1 / +10.0 / +3.4 / +0.5 | 41 / 42 |
| ipd16_sac_2x | +9.43 | 9.38–9.48 | +7.3 / +5.2 / +4.4 | +16.0 / +13.1 / +7.6 / +4.2 | 42 / 42 |
| ipd16 random-init (context) | +11.89 | 11.87–11.91 | +11.8 / +5.6 / +3.2 | +17.2 / +15.2 / +9.5 / +3.2 | 42 / 42 |
| GRAM-T binaural-frame | +3.07 | 3.04–3.10 | +2.1 / +0.4 / +0.2 | +18.5 / +10.4 / +1.4 / +0.2 | 42 / 42 |
| GRAM-T binaural-time | +3.51 | 3.48–3.53 | +7.0 / +1.0 / +0.4 | +14.2 / +7.7 / +1.8 / +0.2 | 42 / 42 |
| PinnaNet (context; Yotam 16:25) | +6.33 | 6.31–6.36 | +5.0 / +2.6 / +2.0 | +22.1 / +13.3 / +4.2 / +2.0 | 42 / 42 |
| *Paper: GRAM-T* | | | *+2.1 / +0.5 / +0.3* | | |
| *Paper: EC (analytic)* | | | *+15.7 / +15.7 / +15.7* | | |

**Profile at −14 dB by frequency (125, 250, 500, 1k, 2k, 4k Hz).**

| Model | 125 | 250 | 500 | 1k | 2k | 4k |
|---|---|---|---|---|---|---|
| ipd16_nosac | 10.3 | 17.5 | 9.2 | 10.9 | 10.1 | 8.8 |
| ipd16_sac | 5.9 | 6.7 | 12.0 | 11.2 | 8.9 | 7.5 |
| ipd16_nosac_2x | 8.4 | 8.2 | 2.4 | 2.4 | 5.7 | 6.0 |
| ipd16_sac_2x | 11.0 | 10.8 | 7.3 | 8.6 | 10.0 | 8.9 |
| random-init | 11.9 | 12.3 | 11.8 | 11.8 | 11.8 | 11.8 |
| GRAM-T binaural-frame | 3.1 | 2.6 | 2.1 | 1.7 | 2.4 | 6.4 |
| GRAM-T binaural-time | 5.3 | 4.5 | 7.0 | 1.6 | 2.2 | 0.4 |
| PinnaNet | 10.0 | 7.7 | 5.0 | 4.0 | 4.3 | 7.1 |

**Pre-registered verdicts (paired differences in the primary score).**

| ID | Verdict | Evidence |
|---|---|---|
| P-B1 (SAC > no-SAC at matched data) | **INCONCLUSIVE** | Opposite signs: 1× sac − nosac = −2.43 (CI −2.50 to −2.36); 2× = +3.91 (CI +3.84 to +4.00). |
| P-B2 (ours, SAC > GRAM-T binaural-frame) | **CONFIRMED** | ipd16_sac: +5.64 (CI +5.59 to +5.69). ipd16_sac_2x: +6.36 (CI +6.31 to +6.41). |
| Sanity (GRAM-T binaural-time vs paper) | **NOT REPRODUCED** | At 500 Hz / −14 dB: +7.0 vs +2.1. It does match at −4 and 0 dB: +1.0 / +0.4 vs +0.5 / +0.3. |

**Reading (interpretation, not part of the rules).**
1. **The ipd16 BMLD is mostly input, not learned.**
   - Random-init ipd16 scores +11.9, at or above every trained ipd16 encoder, and is flat across frequency. The input carries cos/sin IPD explicitly, so the phase inversion reaches the encoder by construction.
   - Pretraining keeps or loses some of that sensitivity; it does not create it. All four trained encoders are at or below random init.
   - So P-B2 "confirmed" is a front-end result: phase features in the input against GRAM-T's magnitude-only log-mel. It is not evidence that SAC learns phase.
2. **SAC vs no-SAC is not a consistent effect.**
   - The sign flips between 1× and 2×.
   - The 1×→2× change in no-SAC (−5.6 dB) is larger than either SAC difference. Single-seed differences of a few dB look like seed or run variation.
   - BMLD here does not separate the arms the way TDOA does (sac_2x 1.05 vs nosac_2x 2.46).
3. **GRAM-T looks like the paper's description.**
   - Large BMLD appears only at very low SNR: +14 to +18 dB at −30 dB, ≤ +0.5 dB at −4 / 0 dB.
   - Our **binaural-frame** model reproduces the paper's 500 Hz row almost exactly (+2.1 / +0.4 / +0.2 vs +2.1 / +0.5 / +0.3).
   - Binaural-time does not reproduce it at −14 dB. Either the paper used the frame variant, or our filled-in protocol choices (SNR definition, duration, broadband masker) shift the low-SNR cells. This is not tested.
4. **Caveats.**
   - The CIs cover trial noise only and are very narrow. They say nothing about pretraining-seed variance, so no ipd16 difference here should be treated as significant across seeds.
   - Protocol choices the paper does not specify are listed in §1.

