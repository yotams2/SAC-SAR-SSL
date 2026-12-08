# SC2-focused track: segment-level SAC with a DTW-MFCC cue

Asked by Yotam on 2026-12-07 at 11:15. The design and all rules were pre-registered in `results/decisions.md` (c248295) before anything was computed. Code: SAC-SAR-SSL `code/dtw_mfcc.py`, `scripts/segsac/`, and `code/spec_objective_pretrain.py` (`--seg-*`, `--real-frames`, `--sched-steps`). Outputs: `/scratch200/yotams2/SAC-SAR-SSL/exp/segsac/`.

**Leakage rule.** No cue, λ or design choice uses the probe TEST or QUERY sets. Phase 0 uses only the SC2 TRAIN split (references) and the VALIDATION split (scoring).

## Phase 0: is DTW-MFCC similarity a keyword cue beyond C2 and GRAM-T? (CPU, 12-07 11:20 → 12:00)

**Cue.**
- Audio: the mid channel of the rendered binaural SC2 clips (2.0 s), DC removed.
- Segment: the clip trimmed by an energy VAD (frames at least as loud as the clip maximum − 30 dB, first to last).
- Features: MFCC c1–c13 (kaldi, C2 it1's settings), with per-utterance CMVN.
- DTW: cosine frame distance, symmetric2 steps, Sakoe–Chiba band of 20 %, cost divided by (n + m).
- The batched GPU/CPU DTW matches a naive loop to 2e-7.

**Data.**
- Refs: the atlas SC2 probe REF draw, from the train split (1,050 clips, 30 per keyword).
- Queries: 2,000 clips from VALIDATION, stratified by keyword, seed 20261207.
- Trimmed lengths: 30 / 76 / 198 frames (min / median / max).

| Readout | Value |
|---|---|
| (a) DTW 1-NN accuracy | **37.9 %** (chance 2.86 %; gate threshold 8.57 %) |
| (a) DTW 5-NN accuracy | 43.1 % |
| (b) perplexity-10 soft-weight label accuracy | 40.7 % |
| median DTW cost: same keyword / other keyword | 0.604 / 0.666 |

(c) Complementarity. Logistic regression is fit on the refs, with C chosen by 5-fold CV, and scored on the queries. The class-score vector has 35 dimensions. The **primary** version is the negated per-class 1-NN DTW distance; the refs' vectors are computed leave-one-out. The secondary version is the per-class perplexity-10 weight mass.

| Base (standard SC2 readout) | Base alone | + 1-NN DTW scores (primary) | Δ | + p10 mass | Δ |
|---|---|---|---|---|---|
| C2 (specobj_c2 s1, mean, 768-d) | 28.9 | 43.8 | **+14.8** | 46.3 | +17.4 |
| GRAM-T binaural-frame (6,144-d) | 74.3 | 75.2 | +1.0 | 75.2 | +1.0 |
| (35-d scores alone) | | 42.4 | | 41.0 | |

**GATE: PASS.** 1-NN 37.9 ≥ 8.57, and Δ(C2) +14.8 ≥ +3.0. The GRAM-T Δ is context only.

**WSJ0 pretraining clips (no labels).**
- Setup: 20 batches × 128 clips. Windows are 4 token columns (0.64 s) at a hop of 2 columns on C2's grid; a window is kept if at least 50 % of its frames are energetic; S = 256 windows per batch.
- Kept windows: **96 %** of 30,720. The −30 dB / 50 % VAD removes little speech on WSJ0.
- DTW cost quantiles (10 / 50 / 90 %): all pairs 0.60 / 0.71 / 0.81; same-clip pairs 0.59 / 0.72 / 0.84. Overlapping same-clip windows are not systematically closer, because per-window CMVN and the shifted content separate them.
- Target mass on same-clip windows before masking: 1.4 % (p90 1.8 %). Only 0.3 % of rows have more than half their mass there.
- Effective neighbours: 10.0 before masking, 10.0 after masking and renormalising.

**Reading.** DTW-MFCC similarity is a strong keyword cue. On its own it beats C2's linear readout (42 vs 29), and it adds about 15 points on top of C2. GRAM-T already carries this information (+1.0).

## Phase 1: segSAC on C2 (dry run 23953756, L40S)

**Implementation.** The segSAC term is added to specobj_c2 in `spec_objective_pretrain.py` via `--seg-*`.
- Segments: windows of 4 columns at a hop of 2, taken from an unmasked forward pass.
- Embedding: the mean of each window's 32 tokens, passed to a fresh head (768 → 768 → 128).
- Cue: exact batched anti-diagonal DTW on the GPU over 32,640 pairs per step.
- Targets: perplexity-10, calibrated over all j ≠ i; then same-clip pairs are set to 0 and each row is renormalised.
- Loss: CWCL with τ = 0.3. As in C3 (bm), the softmax denominator runs over all j ≠ i.

| Dry-run item | Value |
|---|---|
| λ rule: median of ‖∇segSAC‖ / ‖∇CE‖ on the untrained encoder (20 batches) | 1.88 |
| λ for r = 0.25 / 1 / 2.5 | 0.133 / **0.531** / 1.33 |
| step time (C2 1.7, C4p 3.1) | 3.2 s |
| DTW + targets per step | 133 ms = **4.2 %** of the step (fallback threshold 50 %: not triggered) |
| peak GPU memory | 11.9 GB |
| effective neighbours, before / after masking | 10.0 / 10.1 |
| same-clip target mass, before (p90) / after masking | 1.4 % (1.7 %) / **0** |
| windows kept | 96 % |
| segSAC loss, step 10 → 120 (log(S − 1) = 5.54) | 5.59 → 5.51 |
| CE, step 10 → 120 | 4.72 → 4.52 |
| config diff vs specobj_c2 | only seg_* keys |

Launched 12:13 (r = 1, 0.25, 2.5): specobj_segsac_r1 23954151, r025 23954153, r25 23954155, each followed by the standard eval gate.

**GPU estimate (L40S).** About 27 GPU-h for all six runs plus their evals.

## Phase 0 headroom controls (Yotam 12-07 12:55; decisions a351176; context only, the gate stands)

**Setup.** Same refs, queries, logistic regression and 35-d score construction as Phase 0: the per-class 1-NN distance, negated, with refs scored leave-one-out.
- Control (1) builds the scores from the base's own pooled embedding, using cosine distance.
- Control (2) runs DTW over the encoder's own token sequences, using Phase 0's DTW settings. The sequences are exactly the tokens the pooled readout averages; their mean reproduces the stored pooled embeddings (rel. diff ≤ 1.4e-4).
  - C2: 13 columns of 160 ms, 768-d (mean over the 8 frequency rows).
  - GRAM-T: 13 time tokens over its 1-s SC2 crop, 6,144-d.
- The block DTW matches the naive loop to 2e-7.
- Jobs: 23954670 / 71 (tokens), 23954672 / 73 (controls). Output: exp/segsac/phase0/controls_{c2,gramt}.json.

| Base | Score source | 1-NN | Scores alone | Base → base ⊕ scores | Δ |
|---|---|---|---|---|---|
| C2 (base 28.9) | **MFCC-DTW (Phase 0)** | 37.9 | **42.4** | 28.9 → 43.8 | **+14.8** |
| | (1) pooled kNN, raw | 8.8 | 11.6 | → 28.1 | −0.9 |
| | (1) pooled kNN, centred | 10.0 | 12.2 | → 25.9 | −3.1 |
| | (2) token DTW, raw | 11.9 | 14.7 | → 27.6 | −1.4 |
| | (2) token DTW, CMVN | 14.5 | 19.9 | → 28.4 | −0.6 |
| | (2) token DTW, VAD columns, raw | 12.8 | 18.7 | → 26.8 | −2.1 |
| GRAM-T (base 74.3) | **MFCC-DTW (Phase 0)** | 37.9 | **42.4** | 74.3 → 75.2 | **+1.0** |
| | (1) pooled kNN, raw | 25.0 | 31.0 | → 74.5 | +0.2 |
| | (1) pooled kNN, centred | 26.2 | 29.9 | → 74.1 | −0.2 |
| | (2) token DTW, raw | 39.1 | 47.3 | → 74.5 | +0.2 |
| | (2) token DTW, CMVN | 51.5 | **60.7** | → 74.4 | +0.1 |

**Reading (interpretation only; no thresholds were pre-registered).**
- **C2, control (1): the headroom is not the classifier type.** The nearest-neighbour scores from C2's own pooled embedding are weak on their own (11.6–12.2) and add nothing, or hurt (−0.9 / −3.1). MFCC-DTW adds +14.8.
- **C2, control (2): DTW over C2's own tokens falls far short of MFCC-DTW.** On its own it reaches 14.7–19.9, against 42.4, and it adds nothing beyond the pooled base (−0.6 to −2.1). By the pre-agreed reading, this means **"absent from the encoder"**: the duration-tolerant keyword match that MFCC-DTW finds is not present in C2's final-layer tokens in a cosine/DTW-comparable form. It is not a case of information sitting in the tokens and being lost by mean pooling.
- **Caveat on resolution.** C2's sequences are 13 steps of 160 ms, versus about 76 MFCC frames of 10 ms. But GRAM-T's token DTW works at the same 13 steps (47.3 / 60.7 on its own), so coarse steps alone do not explain C2's gap.
- **GRAM-T.** Its own tokens carry more than MFCC-DTW (60.7 vs 42.4 on its own), and all of it is already readable from its pooled embedding (Δ ≤ +0.2 for every score type).
- **Implication for segSAC.** segSAC is not a readout fix for C2: the information has to be put into C2's tokens by training. That is what the segSAC term does, since its targets come from MFCC-DTW and not from C2. The Phase 2 probes test whether it succeeds.

## Phase 2 results (2026-12-08; readouts in decisions.md 12-07 21:47 and 12-08 07:52)
Speech probes, linear (SC2 / SID / ER UA); attn1 and leakage (TDOA / T60 / DRR, spectral encoder on the spatial tasks) are context.

| run | data | λ | SC2 / SID / ER | attn1 | leakage |
|---|---|---|---|---|---|
| C2 (2-seed mean) | WSJ0 1× | — | 28.4 / 38.6 / 53.1 | 28.6 / 32.4 / 53.8 (s1) | 2.93 / 0.124 / 2.53 (s1) |
| segsac_r025 | WSJ0 1× | 0.133 | 37.4 / 29.0 / 53.0 | 29.9 / 7.4 / 50.9 | 2.94 / 0.116 / 2.44 |
| **segsac_r1** | WSJ0 1× | 0.531 | **31.5 / 26.6 / 50.9** | 22.5 / 5.4 / 54.3 | 2.93 / 0.126 / 2.46 |
| segsac_r25 | WSJ0 1× | 1.33 | 33.4 / 26.1 / 53.3 | 23.3 / 4.0 / 52.4 | 2.93 / 0.113 / 2.52 |
| c2sc2 | SC2 train | — | 41.0 / 17.5 / 51.1 | 45.4 / 12.7 / 52.9 | 2.93 / 0.141 / 2.47 |
| **clipsc2** | SC2 train | λ_c 0.118 | **50.3 / 34.4 / 52.9** | 56.4 / 21.1 / 55.9 | 2.93 / 0.116 / 2.48 |
| **segsc2_r1** | SC2 train | 1.73 | **44.8 / 15.7 / 49.8** | 44.8 / 3.4 / 52.7 | 2.95 / 0.121 / 2.50 |

- **WORKS = NO** (segsac_r1: SC2 passes by 0.1; SID −10.5 and ER −0.7 below threshold).
- **MISMATCH CONFIRMED, clip arm, primary reading (C4p − C4 = −0.1 on WSJ0 vs clipsc2 − c2sc2 = +9.3 on SC2); not under the secondary reading (C4p − C2 = +3.7).** segSAC arm: +3.8 on SC2 but +3.1 on WSJ0 → no mismatch. No C4-type arm on SC2, so the +9.3 is not split into cue structure vs regulariser.

### Headroom controls on the 2A checkpoints (context; Phase 0 setup, 2,000 SC2 val queries)
| base | base acc | MFCC-DTW: alone / Δ | pooled kNN raw: alone / Δ | own-token DTW raw: alone / Δ | own-token DTW cmvn: alone / Δ |
|---|---|---|---|---|---|
| C2 | 29.0 | 42.4 / +14.8 | 11.6 / −0.9 | 14.7 / −1.4 | 19.9 / −0.6 |
| segsac_r025 | 38.6 | 42.4 / +8.6 | 19.0 / −1.0 | 32.3 / +3.1 | 33.5 / +3.2 |
| segsac_r1 | 34.7 | 42.4 / +9.5 | 15.9 / +0.8 | 27.3 / +2.5 | 27.6 / +3.4 |
| segsac_r25 | 35.4 | 42.4 / +11.7 | 17.3 / +0.8 | 30.0 / +4.6 | 30.8 / +4.8 |

Reading: segSAC put segment-level information into the tokens (own-token DTW alone 15–20 → 27–34), but most of the MFCC-DTW headroom (+8.6 to +11.7) remains.
