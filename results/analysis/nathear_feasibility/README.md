# NatHEAR: desk feasibility (2026-12-11)

Request: Yotam, 2026-12-11. Metadata and documentation only: no audio downloaded, no GPU used, nothing launched.

## Verdict

**GO for a small eval-only run; NO-GO for the T60 task.**
- The localisation and classification audio is public and fits our clip-level embeddings.
- The T60 audio and labels are not published.
- **Disk decides the scope.** The proposed subset is 31 GB compressed and /scratch200 has about 7 GB above the 60 GB guard, so it must run on node-local disk.
- It also needs a new rule: STATUS.md currently limits external benchmarks to BMLD only.

## 1. Hosting, size, format

| Item | Finding |
|---|---|
| Hosting | Hugging Face, ungated: `labhamlet/NatHEAR-Binaural` (11 tasks) and `labhamlet/Nat-HEAR-Binaural-localization` (2 tasks) |
| Size | 129.4 GB + 7.8 GB; tar.gz shards |
| Audio | binaural (2 channels), 32 kHz; our models need 16 kHz |
| Licence | per source dataset (`LICENSE.txt`); ESC-50 and Mridangam are non-commercial; FSD50K is per clip. The localisation repo says MIT, but its ESC-50 audio is still CC BY-NC |
| Rooms | all splits are rendered from the same 15 Matterport3D houses, so room is **not** held out |
| Noise | generation config: SNR 5–40 dB. T60 tasks have no added noise (paper) |

## 2. Tasks

| Paper name | Full name | Predicts | Main metric | Splits | Clip (s) | Clips | GB |
|---|---|---|---|---|---|---|---|
| **SC-5** | Speech Commands 5h | spoken keyword | accuracy | train / val / test | 1 | 22,890 | 5.4 |
| **LC** | LibriCount | number of speakers (0–10) | accuracy | 5 folds | 5 | ≈ 5,720 | 6.8 |
| **CD** | CREMA-D | emotion | accuracy | 5 folds | 5 | ≈ 7,440 | 8.8 |
| **VL** | VoxLingua107 Top 10 | spoken language | accuracy | 5 folds | 18.6 | ≈ 970 | 4.3 |
| **NS** | NSynth Pitch 5h | pitch | pitch accuracy | train / val / test | 4 | 5,000 | 4.7 |
| **BO** | Beijing Opera | percussion instrument | accuracy | 5 folds | 4.8 | ≈ 240 | 0.3 |
| **Mri-S** | Mridangam Stroke | drum stroke | accuracy | 5 folds | 0.8 | ≈ 6,980 | 1.3 |
| **Mri-T** | Mridangam Tonic | drum tonic | accuracy | 5 folds | 0.8 | ≈ 6,980 | 1.3 |
| ESC-50 | ESC-50 | environmental sound | accuracy | 5 folds | 5 | 2,000 | 2.4 |
| FSD50K | FSD50K | sound tags (multi-label) | mAP | train / val / test | variable | 51,185 | 92.0 |
| DCASE | DCASE 2016 Task 2 | office sound events in time | event onset F (200 ms) | train / val / test | 120 | 72 | 2.0 |
| Localisation (SC-5) | — | 3-D source direction | angular error | train / val / test | 1 | 22,890 | 5.4 |
| Localisation (ESC-50) | — | 3-D source direction | angular error | 5 folds | 5 | 2,000 | 2.4 |
| T60 (SC-5, ESC-50) | — | reverberation time | median abs. error | — | — | **not published** | — |

≈ = first fold × 5. In the Hugging Face metadata, the task names of Mri-S and Mri-T are swapped; the folders are right.

## 3. Protocol and fit

- **Evaluation kit:** `labhamlet/listen-eval-kit`, a fork of HEAR's kit. It wants a module with `load_model`, a sample rate, and `get_scene_embeddings` (plus `get_timestamp_embeddings` for DCASE only).
- **It is not a linear probe.** The kit trains a small network: 1–2 hidden layers of 1,024 units, 4 learning rates, chosen on validation. Scores are not comparable to our ridge / kNN probes.
- **Our embeddings fit as scene embeddings** (one vector per clip). A thin wrapper is enough: resample to 16 kHz, cut or pad to 4.112 s, embed, average.
  - ipd16: our SC2 readout already ignores padding, so 1-s clips work. 5-s clips become 2 windows.
  - CCSR: needs exactly 4.112 s and averages over the padding. On 1-s SC-5 clips about 75 % of its input would be silence: report with a caveat.
- **Skip DCASE:** the only task that needs timestamp embeddings. Skip FSD50K too (92 GB).
- **Domain gap:** NatHEAR is recorded at a simulated head's ears; ipd16 and CCSR were trained on a free-field mic pair. GRAM-T and PinnaNet were trained on the same simulator (70 other houses), so they have a home advantage.

## 4. Published scores: GRAM-T yes, PinnaNet mostly no

| Task | GRAM-T binaural | PinnaNet |
|---|---|---|
| SC-5 | 91.0 | — |
| LC | 72.3 ± 0.7 | — |
| CD | 63.3 ± 1.3 | — |
| ESC-50 | 82.6 ± 3.2 | — |
| Localisation SC-5, median / mean | 23.0° / 29.7° | 18.3° / 25.5° |
| Localisation ESC-50, median / mean | 33.9° / 41.4° | 31.4° / 38.6° |
| T60 SC-5 / ESC-50, median | 0.0146 / 0.0397 | — |

- Sources: GRAM paper Tables 1 and 7 (arXiv 2506.00934v5); both localisation rows are from the PinnaNet model card.
- All other GRAM-T tasks are in Table 1 too: DCASE 93.0, FSD50K 52.8, VL 35.1, NS 67.6, BO 85.6, Mri-S 91.7, Mri-T 78.3.
- PinnaNet's published ESC-50 score (85.4) is on **clean HEAR, not NatHEAR**; it must not go in a NatHEAR table.
- So GRAM-T needs no rerun, except one check that our kit set-up reproduces its localisation score. PinnaNet needs running on SC-5, LC, CD and ESC-50.
- T60: the repo's `make_t60_tasks.py` actually writes SNR labels, not T60. Rebuilding the task needs the clean HEAR audio plus 60.6 GB of test-house impulse responses, and would not match the paper's numbers. Asking the authors is cheaper.

## 5. Proposed subset and cost

| Stage | Tasks | Download | GPU-h (estimate) |
|---|---|---|---|
| 1 | Localisation: SC-5 and ESC-50 | 7.8 GB | ≈ 4 |
| 2 | ESC-50, SC-5, CD, LC | 23.4 GB | ≈ 8 |
| **Both** | 6 tasks, ≈ 63,000 clips | **31.2 GB** | **≈ 10–15** |

- Models (8): ipd16 sac_2x, nosac_2x, sac_rm and one no-SAC RealMAN run, untrained ipd16; CCSR and CCSR+SAC; PinnaNet. Plus GRAM-T for the stage-1 check.
- Estimate basis: ipd16 embedded 8,742 RealMAN clips in about 5 min on GPU; the subset is about 80,000 windows, so under 1 GPU-h per ipd16 model. The kit's training time is a guess (about 0.5–1 GPU-h per model).
- Disk on /scratch200: under 5 GB (embeddings). Audio stays node-local and is deleted.

## 6. Draft plan (NOT launched)

1. Yotam's go, and a rule lifting the "BMLD only" limit. Pre-register what counts as a result.
2. Wrapper + kit environment; dry run on ESC-50 localisation. The kit targets Python 3.7–3.8 and Torch 1.9, so porting is the main risk: about 1 day.
3. Check: GRAM-T must reproduce 23.0° (SC-5) and 33.9° (ESC-50) median before any of our numbers are read.
4. Stage 1. Stop and report.
5. Stage 2 only on a second go.

Nice 100, eval-only, usual node exclusions, and after the RealMAN runs finish.
