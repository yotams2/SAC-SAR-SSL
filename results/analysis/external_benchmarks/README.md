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
| P-B1 | BMLD: SAC > no-SAC at matched data (1× and 2×) | not run |
| P-B2 | BMLD: ipd16_sac, ipd16_sac_2x > GRAM-T binaural-frame | not run |
| P-S1 | SARL azimuth and distance: SAC improves error ≥ 10 % (or ≥ +3 pts) over no-SAC | not run |
| P-S2 | SARL azimuth: ours (SAC) beats GRAM-T | not run |
| P-S3 | SARL elevation, RT60, volume, shape: no SAC effect (±5 %) | not run |
| P-S4 | SARL class: no SAC effect; GRAM-T best | not run |

## Results

None yet.
