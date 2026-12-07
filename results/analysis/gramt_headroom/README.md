# GRAM-T headroom check (Yotam 12-05 17:15)

**Question.** Does SAC-5 add spatial information beyond a strong audio encoder, GRAM-T (binaural-frame)? Or is the SAC gain specific to our weak ipd16 encoder?

**Rule (pre-registered in decisions.md 17:15, commit 078e87f).**
- HEADROOM: ΔR²(TDOA) ≥ 0.10, or ΔR² ≥ 0.05 on any other spatial task.
- NO HEADROOM: ΔR² < 0.02 on all five tasks.
- SMALL HEADROOM: anything else.

HEADROOM only allows *proposing* a GRAM-T + SAC fine-tuning pilot; Yotam and Bracha decide. Nothing launches from this check.

## Verdict: **HEADROOM**

The verdict rests on TDOA alone: ΔR² = **+0.592**, about 6× the 0.10 bar. On T60, DRR, C50 and ABS, ΔR² is +0.0002 to +0.0019, below the 0.02 "none" bar. That matches ipd16_nosac, where SAC also helped only TDOA.

**Caveat on what this means.**
- GRAM-T's input is a 2-channel log-mel spectrogram with no phase. It reaches only R² 0.25 on TDOA, and 0.005 after PCA-256, so almost all of its TDOA signal lies outside the top 256 PCA directions.
- SAC-5's `sac5_tdoa` is a direct GCC-PHAT time-delay estimate.
- So most of the +0.59 is information GRAM-T **cannot compute from its own input**, not information it failed to learn. A GRAM-T + SAC fine-tune can recover the TDOA gain only if the SAC target makes GRAM-T use cues that a magnitude-only mel input still carries (interaural level and spectral differences). The large ΔR² does not show that this is possible.
- A pilot that also adds phase or IPD input channels would be a different model.

## §1 Frozen probes: GRAM-T vs ipd16 (no rerun)

The GRAM-T numbers are the registry row `gramt_bf_r1129` (11-29, current eval code). Lower is better on the spatial tasks (MAE); higher is better on SC2, SID and ER (accuracy %).

| encoder | TDOA | T60 | DRR | C50 | ABS | SC2 | SID | ER |
|---|---|---|---|---|---|---|---|---|
| ipd16_nosac | 2.43 | 0.051 | 1.56 | 0.422 | **0.049** | 19.1 | 15.7 | 49.5 |
| ipd16_sac | 1.31 | **0.047** | 1.57 | **0.390** | 0.051 | 19.4 | 13.0 | 51.3 |
| ipd16_sac_2x | **1.05** | 0.056 | 1.54 | 0.423 | 0.050 | 20.2 | 9.0 | 51.3 |
| GRAM-T (binaural-frame) | 2.94 | 0.070 | **1.40** | 0.399 | 0.067 | **71.2** | **62.4** | **62.9** |

**Readout.** The spatial row and the speech rows use the same GRAM-T readout:
- last layer;
- "raw" tokens, [T, 8 × 768] = 6,144-d;
- mean over the time tokens that cover real audio.

The input is 32 kHz, 2-channel 128-mel, hop 320, in 2-s chunks. A 4.11-s atlas clip becomes 3 chunks, about 52 of 75 tokens real. The model is `labhamlet/gramt-binaural-frame` at rev ec039f2 (MIT licence, 111M parameters), loaded offline from the HF cache. TDOA 2.94 is close to chance, as expected with no phase in the input.

## §2 ΔR² of SAC-5 beyond the GRAM-T embedding

**Method.** Same as the ipd16_nosac check (incremental.py, 12-03):
- data: atlas spatial train split, 4,000 clips, 250 rooms;
- 5-fold CV grouped by room;
- ridge regression, α chosen by inner grouped 5-fold CV over logspace(−3, 4, 15);
- both blocks standardised; SAC-5 cues as trained.

The embedding is 6,144-d, so I added a PCA-256 check. PCA is fitted inside every outer and inner fold after standardising, the cues are appended, and the result is re-standardised. R² is out-of-fold.

| task | GRAM-T base | + SAC-5 | **ΔR²** | PCA-256 base → + SAC-5 (ΔR²) | ipd16_nosac base → + SAC-5 (**ΔR²**) |
|---|---|---|---|---|---|
| TDOA | 0.253 | 0.845 | **+0.592** | 0.005 → 0.910 (+0.905) | 0.677 → 0.918 (**+0.242**) |
| T60 | 0.951 | 0.951 | +0.0002 | 0.944 → 0.946 (+0.0013) | 0.951 → 0.952 (+0.0004) |
| DRR | 0.846 | 0.848 | +0.0019 | 0.821 → 0.829 (+0.0073) | 0.747 → 0.751 (+0.0037) |
| C50 | 0.974 | 0.974 | +0.0002 | 0.966 → 0.967 (+0.0007) | 0.956 → 0.957 (+0.0013) |
| ABS | 0.767 | 0.768 | +0.0008 | 0.722 → 0.724 (+0.0023) | 0.687 → 0.690 (+0.0031) |

Per-cue ΔR² (base ⊕ one cue at a time):

| task | coh_low | coh_mid | coh_high | gcc_phat_max | tdoa |
|---|---|---|---|---|---|
| TDOA | −0.0002 | −0.0000 | −0.0001 | −0.0000 | **+0.5923** |
| T60 | +0.0001 | +0.0000 | +0.0001 | +0.0000 | −0.0000 |
| DRR | +0.0002 | −0.0000 | +0.0001 | +0.0015 | +0.0003 |
| C50 | −0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0001 |
| ABS | +0.0005 | +0.0001 | −0.0000 | +0.0001 | +0.0001 |

**Takeaways.**
1. All of SAC-5's added value is the `sac5_tdoa` cue, on the TDOA task. The other four cues add nothing (≤ 0.0015), for GRAM-T and for ipd16_nosac alike.
2. GRAM-T has *more* TDOA headroom than ipd16_nosac (+0.59 vs +0.24) because its base is much weaker (0.25 vs 0.68). Its input has no phase, while ipd16's has IPD.
3. On the room-acoustic tasks GRAM-T's linear R² is already higher than ipd16_nosac's (DRR 0.85 vs 0.75, ABS 0.77 vs 0.69), and SAC-5 adds nothing there.
4. **The ridge R² ranking does not fully match the §1 probe MAEs.** For example, both encoders reach T60 R² 0.951 here, but GRAM-T's probe MAE is worse (0.070 vs 0.051). The two setups differ in data and metric: here, train-split ridge with room-grouped CV; in §1, frozen MLP probes on the test split.

## Files

- `gramt_incremental.json`: all numbers above.
- `job_23920275.log`: the CPU job log, 6 h 21 min. Embeddings took 13 min; the ridge fits about 70 min per task.
- Code (SAC-SAR-SSL, commit 62abec8):
  - `scripts/cue_atlas/gramt_pemb.py`: embeddings, saved to `exp/cue_atlas/pemb_gramt_spatial_train.npy`, 4000 × 6144.
  - `scripts/cue_atlas/gramt_incremental.py`
  - `scripts/cue_atlas/gramt_headroom.sbatch`
- Smoke test: job 23920260.

## Headroom across bases (Yotam 12-07 ~23:10; pre-registered in decisions.md 12-07 23:15)

**Question.** Is the "SAC-5 adds only TDOA" result specific to our bases? Here the same test runs on the Interspeech SAR-SSL (MC-Conformer) checkpoints, where SAC was shown to help in linear eval. We use CCSR-only as the base. CCSR + SAC is also reported.

**Prediction (Yotam, from the Interspeech Table 1 linear-eval gains).** ΔR² of SAC-5 beyond CCSR-only is ≥ 0.05 on each of TDOA, T60, DRR and C50. That would be unlike ipd16_nosac and GRAM-T, which are ≤ 0.004 on reverb. A task is CONFIRMED if its full-dim ΔR² is ≥ 0.05, otherwise REFUTED. ABS is reported without a prediction.

### Verdict: TDOA, DRR, C50 CONFIRMED; T60 REFUTED

| task | ΔR² beyond CCSR-only | prediction |
|---|---|---|
| TDOA | **+0.180** | CONFIRMED |
| T60 | +0.021 | **REFUTED** (still 50× ipd16_nosac's) |
| DRR | **+0.155** | CONFIRMED |
| C50 | **+0.095** | CONFIRMED |
| ABS | +0.032 | (no prediction) |

### Checkpoints (RunAI copies, used before in B3, 11-29)

| | path (`/scratch200/yotams2/SAC-SAR-SSL/exp/pretrain/…`) | config |
|---|---|---|
| CCSR-only | `sarssl_02041034_r1129/best_model.tar` (best epoch 30) | RunAI 02041034, "RETRY original architecture"; masked CCSR pretraining; `feature_sim_loss` off; 30 ep, lr 1e-3, bs 128; 50k samples; spec / spat dembed 512 / 256 |
| CCSR + SAC | `sarssl_02010901_r1129/best_model.tar` (best epoch 29) | RunAI 02010901, the same, plus SAC (`feature_sim_loss` weight 1, 5 cues: coherence low / mid / high, GCC max, TDOA; temperature 0.15, σ 1; BN in the projection head) |

### Embedding and method

**Embedding.** We use the Interspeech linear-eval readout exactly, i.e. `run_downstream.py --upstream sarssl` with its defaults `ds_embed spat` and `ds_token all`:
- The front end is the `STFTLearner`: 16 kHz, 512-point STFT, hop 256, DC bin dropped, then scaled by the mean |STFT| of mic 1. The input is 256 × 256.
- We take the **spatial encoder's final output, averaged over all 256 time patches**. This 256-d vector is what the LayerNorm + Linear probe head reads.
- The encoder is frozen and in eval mode. Weights are loaded with `load_checkpoint_best` as in lineareval: 210 keys matched, and all 145 spatial-encoder tensors were checked equal to the checkpoint.

**Clips.** These are the same 4,000 atlas spatial-probe train clips (250 rooms) used for the other bases. They are 4.112 s, 2-ch, 16 kHz, which is already SAR-SSL's input format, so the input pipeline did not change.

**Method.** This is `gramt_incremental.py`'s method, unchanged:
- grouped-by-room 5-fold CV;
- ridge regression, α chosen by inner grouped CV;
- SAC-5 = `tcues_spatial_train` `sac5_*` (ipd16 normalisation + clamp).

The PCA-256 check is only a whitening rotation here, because D = 256. It agrees with full-dim within 0.03 everywhere.

### Base × task ΔR² of SAC-5 (full-dim; PCA-256 in brackets)

| base | TDOA | T60 | DRR | C50 | ABS |
|---|---|---|---|---|---|
| **SAR-SSL CCSR-only** | **+0.180** (+0.202) | +0.021 (+0.025) | **+0.155** (+0.163) | **+0.095** (+0.100) | +0.032 (+0.044) |
| SAR-SSL CCSR + SAC (context) | +0.007 (+0.007) | +0.007 (+0.007) | +0.000 (+0.000) | +0.008 (+0.009) | +0.001 (+0.003) |
| ipd16_nosac | +0.242 | +0.000 | +0.004 | +0.001 | +0.003 |
| GRAM-T (binaural-frame) | +0.592 (+0.905) | +0.000 (+0.001) | +0.002 (+0.007) | +0.000 (+0.001) | +0.001 (+0.002) |
| PinnaNet | +0.010 (+0.051) | +0.000 (+0.001) | +0.001 (+0.007) | +0.000 (+0.001) | +0.001 (+0.005) |

### Base R², and what SAC training did

| task | CCSR-only | CCSR + SAC | CCSR-only ⊕ SAC-5 | ipd16_nosac | GRAM-T | PinnaNet |
|---|---|---|---|---|---|---|
| TDOA | 0.745 | **0.951** | 0.925 | 0.677 | 0.253 | 0.920 |
| T60 | 0.690 | **0.827** | 0.711 | 0.951 | 0.951 | 0.947 |
| DRR | 0.475 | **0.701** | 0.630 | 0.747 | 0.846 | 0.840 |
| C50 | 0.774 | **0.898** | 0.870 | 0.956 | 0.974 | 0.973 |
| ABS | 0.509 | **0.636** | 0.541 | 0.687 | 0.767 | 0.754 |

Per-cue ΔR² beyond CCSR-only (base ⊕ one cue):

| task | coh_low | coh_mid | coh_high | gcc_phat_max | tdoa |
|---|---|---|---|---|---|
| TDOA | −0.000 | +0.001 | −0.000 | −0.000 | **+0.180** |
| T60 | +0.000 | +0.003 | +0.015 | +0.001 | −0.000 |
| DRR | +0.024 | +0.038 | **+0.128** | **+0.124** | +0.000 |
| C50 | +0.007 | +0.032 | **+0.088** | +0.036 | +0.000 |
| ABS | +0.015 | +0.008 | +0.023 | +0.019 | −0.000 |

### Reading

1. **The headroom depends on the base.** On the room tasks, SAC-5 adds a lot to CCSR-only (DRR +0.16, C50 +0.10) and nothing to ipd16_nosac, GRAM-T or PinnaNet (≤ 0.004).
   - CCSR-only is by far the weakest of the four bases on the room tasks. Its DRR R² is 0.48, against 0.75–0.85 for the others, and its C50 R² is 0.77, against ≥ 0.96.
   - The coherence and GCC-max cues therefore carry linearly readable reverb information that CCSR-only lacks but the other bases already contain.
   - On T60 the gap is smaller (+0.02), even though CCSR-only's T60 base is also weak (0.69). Most of the T60 information it lacks is not in SAC-5 either.
2. **SAC training raised R² on every task, and by more than appending the cues does.**
   - On TDOA, T60, DRR, C50 and ABS, R²(CCSR + SAC) is higher than R²(CCSR-only ⊕ SAC-5): 0.951 / 0.827 / 0.701 / 0.898 / 0.636 vs 0.925 / 0.711 / 0.630 / 0.870 / 0.541.
   - Once SAC is trained in, the cues add ≤ 0.008.
   - So the SAC loss did more than copy the 5 cues into the embedding. T60 is the clearest case: +0.137 from training vs +0.021 from the cues.
3. **Our bases are already where SAR-SSL + SAC ends up on the reverb tasks, or beyond it.** ipd16_nosac reaches T60 / C50 R² 0.95 / 0.96 and GRAM-T 0.95 / 0.97, against 0.83 / 0.90 for CCSR + SAC. This explains why the Interspeech reverb gains do not carry over to our encoders: those gains closed a gap that our bases do not have.

**Caveats.**
- The SAC-5 values here use the ipd16 run's normalisation. The Interspeech run used its own p1 / p99 stats. With in-fold standardisation the two differ only through clamping.
- These are train-split ridge R² values with room-grouped CV. They do not reproduce the frozen-probe MAEs on the test split. In B3 (11-29, current eval code), CCSR + SAC had a *worse* T60 MAE than CCSR-only (0.214 vs 0.192), while the Feb RunAI grid gave 0.115. Here its T60 R² is clearly higher.
- Each checkpoint is a single seed.

**Files.**
- `sarssl_incremental.json`: all numbers above.
- `job_23962954.log`: CPU, 26 min in total, of which the embeddings took 4 + 3 min. The smoke run was 23962952 (64 clips).
- Code (SAC-SAR-SSL 924b460): `scripts/cue_atlas/sarssl_pemb.py`, `sarssl_incremental.py`, `sarssl_headroom.sbatch`.
- Embeddings: `exp/cue_atlas/pemb_sarssl_{ccsr,ccsrsac}_spatial_train.npy` (4000 × 256).
- The PinnaNet numbers come from `pinnanet_incremental.json` in this folder (= exp/cue_atlas copy) (job 23958783, 21:17).
