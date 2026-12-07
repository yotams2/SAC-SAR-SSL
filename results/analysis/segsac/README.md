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
