# Spectral-side diagnostics (Yotam 11-29; eval only, nice 100)

Goal: find what limits SC2 / SID / ER before designing a spectral pilot (P1 / P5).

**Code:** sac-ssamba `src/binaural_dual_stream_sac/spectral_diag.py`, `scripts/spectral_diag.sbatch`. Jobs 23829725–29: about 45 GPU-min in total, against an estimate of ~3 GPU-h.

**Data, splits and probe recipe:** pretrain_probe.py's, exactly.
- SC2: 30 clips per keyword per split.
- SID: 200 speakers × 8 reference / 4 query.
- ER: IEMOCAP fold 1, 250 reference clips per class + the fold's test session.
- Linear probe: AdamW logistic regression, 300 full-batch steps, on features standardised with reference statistics.
- These are small-sample proxies for comparing models with each other, not full-benchmark accuracies.

**Check:** the per-layer capture's last layer equals the encoder output, and readout (a) equals `pretrain_probe._joint_spec_batch` (max |diff| 5e-7). Every (a) value reproduces the existing `*_spec_probe` rows.

## The current probe input (what (a) is)

- **Windows:** 4.112-s windows of the mid-channel 128-mel log (shared SAR-SSL STFT), standardised with the checkpoint's stats.
- **Padding:** a 1-s SC2 keyword fills about 63 of the 256 frames. The rest are set to **0 after standardising**, i.e. the dataset-mean log-mel, not silence, noise or a repeat. The encoder runs on all 16 time columns, so its bidirectional context includes the padding.
- **Readout:** the last layer, CLS dropped, mean over only the time columns that hold audio.
  - **SC2** also averages the 8 frequency rows (768-d).
  - **SID / ER** keep the 8 rows **concatenated (6,144-d)**, averaged over up to two windows.
- So the pooled vector already excludes padding. Pooling the padding in ("all cols") changes SC2 by −0.5 to +2.0 points.

## Readouts

| readout | definition |
|---|---|
| all cols | mean over all 16 columns, padding included |
| repeat-pad | the clip tiled to fill the window |
| mean+std | over the last layer's active tokens |
| attention | one learned query + linear head |
| best layer | the best of the per-layer linear probes (mean over active tokens; layer i = the final norm of the residual stream after block i) |
| wsum | learned softmax layer weights + linear head |

**Caveat on wsum:** under the fixed 300-step recipe its layer weights stay within ±30% of uniform (V1b-A′-noanc SC2: 0.030–0.052, against 0.042 uniform). It is therefore close to a plain average of all layers, not a tuned SUPERB weighting. Read the best-layer column instead.

**Other rows:**
- **HF models:** the mid-channel waveform, every hidden state (13 = embeddings + 12 layers); readout (a) = last-layer mean.
- **Teacher, dry sources:** from the 11-17 mono probe (readout (a) only). The dry SC2 / VoxCeleb / IEMOCAP audio is not on scratch, so it was not rerun. Its SC2 subset is drawn from the mono lists, so it is not the identical clips.

### SC2 (35 keywords; linear acc %)

| model | a: current | all cols | repeat-pad | mean+std | attention | last layer, mean | best layer | layer sum (wsum) |
|---|---|---|---|---|---|---|---|---|
| V1b-A′-noanc 10 ep (ref) | 24.7 | 24.8 | 26.9 | 30.0 | 27.2 | 24.7 | 24.7 (L24/24) | 22.3 |
| final noanc 30 ep s1 | 22.5 | 24.5 | 26.4 | 30.4 | 25.7 | 22.5 | 23.8 (L19/24) | 20.5 |
| C 30 ep | 23.8 | 23.3 | 24.3 | 27.0 | 27.6 | 23.8 | 23.9 (L22/24) | 19.2 |
| V1a λ1 | 26.0 | 25.6 | 30.7 | 32.7 | 34.9 | 26.0 | 26.0 (L23/24) | 18.2 |
| A | 14.8 | 15.5 | 18.0 | 14.7 | 12.9 | 14.8 | 16.1 (L12/24) | 14.9 |
| random init | 5.7 | 6.1 | 5.0 | 10.5 | 4.4 | 5.7 | 5.9 (L15/24) | 5.6 |
| teacher (mono LibriSpeech SSAMBA), binaural mid | 26.4 |  |  | 28.4 | 29.8 | 26.4 | 28.8 (L9/12) | 26.4 |
| WavLM Base+ (mid) | 77.1 |  |  | 78.6 | 78.3 | 77.1 | 77.1 (L13/13) | 76.4 |
| HuBERT Base (mid) | 68.9 |  |  | 72.1 | 77.0 | 68.9 | 71.4 (L9/13) | 72.2 |
| input log-mel, mean+std (floor) | 29.3 |  |  |  |  |  |  |  |
| teacher, dry sources (11-17 probe; readout a only) | 34.5 | | | | | | | |

### SID (200 speakers; linear acc %)

| model | a: current | all cols | repeat-pad | mean+std | attention | last layer, mean | best layer | layer sum (wsum) |
|---|---|---|---|---|---|---|---|---|
| V1b-A′-noanc 10 ep (ref) | 45.1 | 30.6 | 31.4 | 30.5 | 15.9 | 30.6 | 31.9 (L14/24) | 27.6 |
| final noanc 30 ep s1 | 47.5 | 30.2 | 29.7 | 29.6 | 24.1 | 30.2 | 30.9 (L15/24) | 27.6 |
| C 30 ep | 45.9 | 27.1 | 28.6 | 27.1 | 10.1 | 27.1 | 28.0 (L22/24) | 23.0 |
| V1a λ1 | 48.7 | 34.6 | 34.6 | 38.0 | 31.7 | 34.6 | 35.5 (L20/24) | 27.9 |
| A | 34.0 | 18.6 | 19.4 | 19.7 | 14.5 | 18.6 | 20.5 (L18/24) | 19.2 |
| random init | 36.6 | 5.0 | 5.5 | 12.7 | 3.1 | 5.0 | 5.4 (L10/24) | 5.5 |
| teacher (mono LibriSpeech SSAMBA), binaural mid | 40.3 |  |  | 28.6 | 21.0 | 22.4 | 26.0 (L9/12) | 24.4 |
| WavLM Base+ (mid) | 23.7 |  |  | 23.1 | 17.9 | 23.7 | 49.9 (L5/13) | 47.4 |
| HuBERT Base (mid) | 30.9 |  |  | 29.1 | 21.1 | 30.9 | 46.4 (L5/13) | 46.2 |
| input log-mel, mean+std (floor) | 35.4 |  |  |  |  |  |  |  |
| teacher, dry sources (11-17 probe; readout a only) | 30.1 | | | | | | | |

### ER (IEMOCAP fold 1; linear UA %)

| model | a: current | all cols | repeat-pad | mean+std | attention | last layer, mean | best layer | layer sum (wsum) |
|---|---|---|---|---|---|---|---|---|
| V1b-A′-noanc 10 ep (ref) | 54.7 | 56.1 | 56.7 | 54.6 | 55.9 | 55.5 | 56.3 (L19/24) | 55.3 |
| final noanc 30 ep s1 | 55.3 | 58.3 | 55.6 | 56.6 | 56.9 | 57.2 | 57.2 (L24/24) | 55.9 |
| C 30 ep | 55.3 | 55.1 | 54.3 | 54.1 | 56.0 | 54.2 | 56.6 (L16/24) | 55.2 |
| V1a λ1 | 56.1 | 60.6 | 58.0 | 57.0 | 59.4 | 61.6 | 61.6 (L24/24) | 54.9 |
| A | 53.3 | 53.7 | 55.6 | 52.7 | 57.1 | 53.0 | 53.8 (L14/24) | 52.1 |
| random init | 47.5 | 46.6 | 41.9 | 48.1 | 50.1 | 46.1 | 46.3 (L17/24) | 45.2 |
| teacher (mono LibriSpeech SSAMBA), binaural mid | 53.8 |  |  | 56.9 | 58.2 | 56.0 | 56.8 (L11/12) | 55.7 |
| WavLM Base+ (mid) | 58.7 |  |  | 59.4 | 61.1 | 58.7 | 63.2 (L10/13) | 63.6 |
| HuBERT Base (mid) | 55.9 |  |  | 57.2 | 59.1 | 55.9 | 58.2 (L2/13) | 61.3 |
| input log-mel, mean+std (floor) | 52.8 |  |  |  |  |  |  |  |
| teacher, dry sources (11-17 probe; readout a only) | 58.3 | | | | | | | |

## Where is the limit?

**SC2: the teacher and the encoder, not the readout.**
- The readout matters, but only up to the input floor:
  - mean+std or attention pooling adds 3–9 points (V1a 26.0 → 34.9; reference 24.7 → 30.0);
  - repeat-padding adds up to 4.7 (V1a 30.7);
  - no layer beats the last one.
- Even the best readout of the best encoder (34.9) is only about 5 points above the **input log-mel floor (29.3)**. Under the current readout, every joint encoder is *below* that floor (22.5–26.0).
- The dry-speech teacher is no better: 26.4 on the binaural mid channel (best layer 28.8, attention 29.8), and 34.5 on dry audio. The teacher's content features are themselves near the log-mel floor at this probe size, and reverberation costs it 8 points.
- WavLM Base+ gets 77.1 and HuBERT Base 68.9 on the same reverberant clips with a plain last-layer mean.
- So the SC2 gap to the SSL models (about 45 points) is in the representation class: SSAMBA trained on LibriSpeech log-mel, 16×16 patches, 256-ms columns, so a 1-s keyword is about 4 columns. A better readout cannot close it.
- **Lever for P1 / P5:** a stronger content teacher (WavLM / HuBERT layer targets, which also carry phonetic detail on reverberant input), and finer time resolution.

**SID: the current readout carries most of it, through per-band spectral statistics.**
- (a) concatenates the 8 frequency rows, and that alone is worth about 15 points: every mean-pooled readout of the swap-trained encoders scores 27–38 (A 15–20), against 45–49 for (a).
- **Random init scores 36.6** with (a), and the log-mel floor scores 35.4. Most of the current SID number is band-level timbre that any encoder passes through.
- The swap-trained encoders add 8–12 points over random init with (a) (V1a 48.7, the best). A (34.0) is below random init.
- That is on par with the SSL models' best layer (WavLM 49.9 at layer 5, HuBERT 46.4 at layer 5; their last layers are poor, 23.7 / 30.9).
- SID is not the bottleneck. When the readout changes, report it with the same row-concatenated pooling.

**ER: a narrow band, close to the SSL models.**
- Everything lies between 52.8 (log-mel floor) and 63.6 (WavLM wsum).
- The joint encoders reach 54.7–61.6 with the right readout. V1a's last layer, mean-pooled, gives 61.6, within 2 points of WavLM.
- The readout choice (last-layer mean vs row concat) is worth 1–6 points.

**Overall:**
- The **readout** is a secondary factor: +3–9 on SC2, and SID depends on keeping the frequency rows.
- The **teacher** is the main limit on content (SC2). The dry-speech SSAMBA teacher is itself at the log-mel floor on reverberant speech, so distilling from it (V1a / V1b) cannot lift SC2 much.
- The **encoder** reaches the teacher's level on SC2 and beats it on SID / ER.
- For an SC2-oriented P1 / P5, change the content teacher (e.g. WavLM / HuBERT layer targets), not the probe.
- For reporting, use mean+std (or attention) pooling for SC2 and keep the row-concatenated readout for SID. Record the readout with every number.
