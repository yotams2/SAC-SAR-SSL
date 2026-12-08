# PinnaNet headroom test (Yotam 2026-12-07 16:25; pre-registered decisions.md 16:40)

**Question.** Does SAC-5 still add TDOA information beyond an encoder whose *input* already carries phase (per-band ITD)
and whose MAE objective reconstructs it?

## Model
- `labhamlet/PinnaNet` @ `16299028efbaf79eb08717de991a61b2c480173b` (pinned), HF cache `/scratch200/yotams2/hf` (428 MB; `refs/main` written by hand → the pinned snapshot, for offline loads).
- **No licence on the model card** (no paper either; card only). Eval-only use here.
- GRAM-Binaural ViT-B (12 × 768, patches 16 mel × 8 frames, 8 × 25 grid per 2 s) + 3rd input channel = ITD per mel band / frame
  (IPD = ∠R − ∠L per STFT bin, cos / sin through the mel filterbank, atan2 / 2πf_c, clip ±1 ms); MW-MAE, log-mel + ITD loss, AudioSet naturalistic scenes, 500k steps.
- Custom code read before running (torch / torchvision / timm only; no I/O or network at import).
- The ITD channel is computed **inside the model's own feature extractor** from raw 32-kHz binaural audio, left ear first: confirmed.

## Our wrapper (`sac-ssamba/src/gramt_wrapper/pinnanet_encoder.py`)
Same interface as `GRAMTEncoder`: 16 → 32 kHz, the official extractor's `_extract_fbank_features`, official `get_audio_representation(strategy='raw')`
(last layer after final LN, [T_tokens, 6,144]); callers pool over real time tokens exactly as for GRAM-T.
**Deviation from the card default:** `loudness_normalise=True` (joint −14 dBFS gain, ILDs kept) to match our GRAM-T rows; the card evaluates without it. Kept ON by Yotam (12-07 17:45).
Smoke 23958585 PASS: ITD buffers from the checkpoint (1.69 µs / 236.6 µs = card); synthetic 0.25-ms right-ear delay → ITD −0.25 ms in bands with f_c < 2 kHz (sign: + = right ear first);
wrapper == official extractor + model, max |diff| 0; atlas 4.112-s clips → 52 real tokens, finite 6,144-d embeddings.

## Runs (all nice 100, eval only)
| Part | Job | What |
|---|---|---|
| (1) frozen probes | 23958782 `pinna_probes` | label `pinnanet`: TDOA / T60 / DRR / C50 / ABS, lineareval, exactly gramt_bf_r1129's protocol (R8, 20 ep, lr 1e-3 / 1e-4); tasks serial, each task's `.tar` checkpoints deleted after its test JSON exists (disk; segSAC first) |
| (2) headroom | 23958783 `pinna_headroom` (CPU) | `cue_atlas/gramt_pemb.py` (PEMB_TAG=pinnanet) + `gramt_incremental.py` (INC_TAG=pinnanet) → `exp/cue_atlas/pinnanet_incremental.json` |
| (3) BMLD (context) | 23958784 `bmld_pinnanet` | same bmld.py / settings; row in bmld_stats, not in P-B1 / P-B2 |

## Pre-registered reading (TDOA, full-dim primary; PCA-256 check)
STRONG HEADROOM = ΔR²(TDOA) ≥ 0.10 beyond PinnaNet → "phase input is not enough; the objective matters"; WEAK = 0.02–0.10; NONE = < 0.02.
Also reported: base R²(TDOA) PinnaNet vs GRAM-T 0.253 (what the ITD channel alone buys). References: GRAM-T ΔR²(TDOA) +0.592, ipd16_nosac +0.242.

## Results (2026-12-08; readout in decisions.md 12-08 07:52): **NO HEADROOM**
| | TDOA | T60 | DRR | C50 | ABS |
|---|---|---|---|---|---|
| ΔR² of SAC-5 beyond PinnaNet (full 6,144-d) | **+0.010** | +0.0001 | +0.0011 | +0.0001 | +0.0007 |
| same, PCA-256 check | +0.051 | | | | |
| base R² PinnaNet (GRAM-T TDOA 0.253) | 0.920 | 0.947 | 0.840 | 0.973 | 0.754 |
| frozen probe MAE PinnaNet | **0.98** | 0.085 | 1.29 | 0.41 | 0.073 |
| GRAM-T binaural-frame | 2.94 | 0.070 | 1.40 | 0.40 | 0.067 |
| ipd16_sac / ipd16_sac_2x | 1.31 / 1.05 | 0.047 / 0.056 | 1.57 / 1.54 | 0.39 / 0.42 | 0.051 / 0.050 |

TDOA ΔR² +0.010 < 0.02 → NONE (PCA-256: +0.051 = WEAK). PinnaNet's ITD input + MAE already carries what SAC's TDOA cue adds linearly; it has the best frozen TDOA of any encoder here, but worse T60 / ABS than ipd16. BMLD +6.33 (context). Loudness normalisation ON (Yotam 17:45).
