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
