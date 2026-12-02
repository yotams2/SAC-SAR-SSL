# RQ3: the spectral objectives (C1, C2 it1, C2-it2, C3)

Written 2026-12-02 in answer to Yotam's 09:00 questions. Code is in `SAC-SAR-SSL/code/spec_objective_pretrain.py` (SOP below), `stage2_pretrain.py` (S2), `hubert_kmeans_labels.py`, `hubert_it2_labels.py` and `dump_mfcc.py`. Launch arguments are in `scripts/specobj_args.sh`.

## A1. Training loss of each arm

All four arms share the backbone and recipe of specmono10: a 24-layer SSAMBA base (d 768, 16 × 16 patches, stride 16, 8 frequency rows × 26 time columns = 208 patches + CLS), AdamW 4e-4 (betas 0.95 / 0.999, wd 5e-8), 5 % warm-up then cosine to 0.01 × lr, gradient clip at 3 × the running median of 200 norms, batch 128, 10 epochs on the first 50,000 'pretrain' clips (SOP 200-263). **Each arm has exactly one loss term with weight 1 (`out['loss']` = that term), and there are no auxiliary terms or regularisers.** AMBAModel is built with `pretrain_stage=True`, so SSAMBA's MPG / MPC heads (`gpredlayer`, `cpredlayer`) exist as parameters. No loss uses them, so they get no gradient (only the 5e-8 weight decay) and are not used at eval. The SSAMBA MPG / MPC objectives are *not* present. They were specmono10's objective, and SOP replaces them.

**C1, MAE-style** (SOP 146-162)

- Masking: 166 of the 208 patches (ratio 0.8), chosen uniformly at random for each clip and independently per patch (no spans). The **encoder sees only the 42 visible patches + CLS**: masked tokens are dropped after the position embedding and grid order is kept (SOP 147-151).
- Decoder (pretraining only): Linear 768→512, visible tokens scattered back, a learned mask token at the masked positions, a learned decoder position embedding, 8 pre-norm Transformer layers (d 512, 16 heads), LayerNorm, and Linear 512→256 (one patch).
- Target: the normalised log-mel input, cut into patches; each patch is z-scored by its own mean / std (MAE `norm_pix_loss`, SOP 157-158).
- Loss: L_C1 = (1 / |M|) Σ_{p∈M} (1/256) ‖x̂_p − norm(x_p)‖², over the **masked patches only** (SOP 159-161). The zero-padded frames 409-415 sit inside the last column's patches and are part of those targets.

**C2, HuBERT iteration 1** (SOP 164-175, labels from `hubert_kmeans_labels.py`)

- Masking: **whole time columns**, 13 of the 26 (50 %), in spans of 1-3 columns at random places (SOP 90-100, 164-165). All 8 rows of a masked column are replaced by SSAMBA's learned `mask_embed` + position embedding. The **full sequence (208 + CLS) goes through the encoder** (SOP 166-168).
- Targets: k-means IDs, k = 100, of the 39-dim MFCC frames (kaldi mfcc 13 with use_energy False, + Δ + ΔΔ; 25 ms / 10 ms on the mid channel, DC removed; the same 409 frames as the fbank input; no CMVN). MiniBatchKMeans is fit on a seeded 10 % of the training clips (5,000 clips, 2.05 M frames).
- Head: one Linear 768 → 16 × 100 per patch, giving logits for the 16 frames of that patch's column (SOP 169).
- Loss: L_C2 = mean over S of CE(logits_{p,f}, ID_f), where S = {(masked patch p, frame f of p's column) : f is a real frame} (SOP 170-173). This is computed over **masked patches only**. Each frame's ID is predicted 8 times, once from each of the column's 8 row patches. For one clip, |S| ≈ 8 × 13 × 16 minus padded frames.

**C2-it2, HuBERT iteration 2** (new, `--k 500`, labels from `hubert_it2_labels.py`)

- Masking, head shape, CE and weights are exactly as C2. The only differences are k = 500 and the labels.
- Targets: k-means (k = 500, it1's MiniBatchKMeans settings) on **C2 s1's residual stream after layer 12 of 24**. The layer is fixed in advance, and no downstream labels are used.
- Features: unmasked input, eval mode. The 8 row tokens of each time column are averaged, giving one 768-d vector per column. Fit on a seeded 10 % of the training clips (5,000 clips × 26 columns = 130,000 vectors); preval is never used for the fit.
- The encoder has no frame-level tokens, so **the labels are column-level (160 ms)**. Each column's ID is repeated over its 16 frames so the trainer, head and loss run unchanged. This is the one unavoidable difference from it1's 10-ms frame labels. info.json reports the cluster-usage entropy and the subsample size.
- Initialised from scratch, seed 1.

**C3, soft HuBERT / frame-level SAC on MFCC distances** (new, `--objective softhubert`). See the design note below.

## A2. What makes the encoder "spectral"

- **Signal.** It sees only the **mid channel m = (L + R) / 2** of the raw binaural clip, DC removed per clip (S2 86-97; the same in `mfcc39`). Neither ear is seen on its own. ILD, the L − R difference and the channel order cannot reach it as such, because m is symmetric in L and R, so swapping the channels changes nothing.
- **Interaural leak.** IPD is not fully gone. |M|² = ¼(|L|² + |R|² + 2|L||R|cos IPD), so a lateral source puts an IPD-dependent comb filter (notches) on the mid log-mel. In principle this is a weak interaural cue. In practice the leakage probes show no usable TDOA: 2.92-2.94 for all C runs vs 2.92 at random init.
- **Front end.** The input is torchaudio `kaldi.fbank` with htk_compat, a Hann window of 25 ms (400 samples, FFT 512) and a 10 ms hop, the **power** spectrum, 128 mel bins, log, no dither and no energy term. That gives 409 frames, zero-padded to 416, normalised as (x − mean) / (2 std) with the training set's global stats (S2 86-104, SOP 137-139). **Phase is discarded.** The patches are 16 mel bins × 16 frames (160 ms), non-overlapping.
- **Steering.**
  - **C1:** none. It reconstructs the normalised log-mel, and reverb tails are part of that target. Per-patch normalisation removes a patch's level and offset, but not its decay shape.
  - **C2 / C3:** short-time (25 ms) MFCC targets of the reverberant mid signal. They favour the local spectral envelope, which is mostly phonetic content, over long-range structure. But they are **not room-invariant**: there is no dereverberation and no CMVN, c0 (overall log-energy) is kept, Δ / ΔΔ follow energy decay, and room colouration shifts the envelope.
  - **C2-it2:** its targets come from C2's own features, so they inherit whatever room information C2 learned.
  - Nothing in any objective penalises room information. So **"spectral" means: a log-mel magnitude of the mid channel, with no interaural channels, as input; for C2 / C3, short-time spectral-envelope (MFCC) targets; and no room-invariance constraint.** It is an input convention plus a target choice, not a guarantee.
- **Room information: yes, it can learn it, and it does.** Reverb tails, the energy decay and the DRR-related envelope smearing are all visible in a 4-s log-mel. The leakage probes confirm it: T60 is 0.126-0.139 for C1 / C2 (both seeds) vs 0.194 at random init. For reference, the spatial ipd16_sac encoder reaches 0.047 and raw WavLM L5 reaches 0.101. DRR, though, sits at the random floor (2.32-2.53 vs 2.46).

## C3 design note (posted before launch)

- **Loss.** This is SAC / CWCL in one group, the same formula as `sac-ssamba/src/sac/sac_model.py` `sac_loss`:
  - z_i = the head embedding of sampled frame i;
  - s_ij = cos(z_i, z_j) / τ with **τ = 0.3** (the SAC default);
  - w_ij = exp(−(d_ij / σ)²), where d_ij = the Euclidean distance between the 39-dim MFCCs of frames i and j;
  - **σ = median_{i≠j} d_ij / √ln 2**, computed per batch. This is SAC's label-free `dynamic_batch_median` rule: w = 0.5 at the median distance.
  - L_C3 = (1/N) Σ_i −Σ_{j≠i} (w_ij / Σ_{k≠i} w_ik) · (s_ij − log Σ_{k≠i} exp s_ik).
  - It is the only term, with weight 1, and there are no auxiliary terms.
- **Same MFCC basis as C2 it1.** These are exactly the frames k-means saw: raw 39-dim, no normalisation, so k-means' Euclidean metric and C3's distance agree. `dump_mfcc.py` checks that it1's k-means reproduces the stored it1 labels from the dumped features.
- **Masking and encoder** are exactly as C2: 13 of 26 columns in spans of 1-3, `mask_embed`, the full sequence through the encoder.
- **Head:** per masked patch, Linear 768 → 16 × 256, which gives one 256-d embedding per frame of its column. This mirrors C2's 16 × K logits.
- **Frames sampled per clip:** 8 distinct (column, frame) pairs, drawn uniformly from the masked columns' real frames. Each pair uses a random row (frequency patch) of its column, so no frame is drawn twice.
- **Batch construction:** the same loader as C2: 128 clips, shuffled per epoch with a seeded permutation. That gives **N = 1024 anchors per batch**. Every other sampled frame in the batch, including frames from the same clip, is a candidate, weighted by its MFCC similarity. Nothing is a hard positive or a hard negative.
- **Logged:** the loss, σ, and the **effective number of neighbours** exp(H(w_i·)) of the targets.
- **Risk:** in the mono clip-level setting, the median rule gave near-uniform targets (about 55 of 63 effective neighbours at batch 64, `sac_floor_check` 11-15). With 1024 MFCC frames the targets may be flat too, so the dry run reports eff_nb. If they are near-uniform, the loss behaves like plain instance spreading, and C3 can only fail by being uninformative.
- **Readout and rule:** the same readout and rule as C2-it2, against the C2 it1 2-seed mean.

## Pre-launch checks (2026-12-02, 09:20)

- **C2-it2 labels** (`hubert_it2_labels.py`, job 23877052, 9.8 min):
  - Fit subsample: 5,000 clips × 26 columns = 130,000 vectors; inertia 68.1 per vector.
  - Training columns: all 500 clusters used, max share 0.43 %, usage entropy 6.13 nats = 8.85 bits (98.7 % of log 500), perplexity 461.
  - Preval: 499 used, max share 3.9 %, entropy 5.72 nats (92.0 %), perplexity 304.
- **C2-it2 dry run** (23877054): PASS. CE 6.34 → 6.04 in 40 steps (log 500 = 6.21). The config diff vs specobj_c2 shows only the allowed keys.
- **C3 MFCC dump** (23877053): the it1 k-means reproduces the stored it1 labels exactly (agreement 1.0000 on 200 clips).
- **C3 dry run** (23877058): PASS mechanically, but **the targets are near-uniform**:
  - effective neighbours exp(H(w_i·)) ≈ 987 of 1023 (val 982);
  - σ ≈ 76 (the raw MFCC distances are dominated by the high-variance coefficients);
  - loss 6.95, barely below the uniform-target value log 1023 = 6.93;
  - gradient norm 2.1 at step 10, 0.08 at step 40.
- The median rule puts w = 0.5 at the median distance, so most pairs get large weights. As specified, C3 is close to plain instance spreading. **Training 23877059 is held** pending Yotam's choice of a label-free sharpening.

## C3 v2: perplexity targets (Yotam 12-02 09:45)

- Targets: SAC's perplexity-calibrated targets (`perplexity_targets`, copied into SOP as `perplexity_targets_masked` with an allowed-pair mask) at a **fixed perplexity of 30**.
- Unchanged from the first design: masking, head (768 → 16 × 256), 8 frames per clip (N = 1024) and τ = 0.3.
- Feature variants:
  - **(a) `std`:** it1's raw 39-dim MFCC, standardised per dimension with the global mean / std of a seeded 2,000-clip training subsample.
  - **(b) `nc0cmvn`:** c0, Δc0 and ΔΔc0 dropped (36 dims), then per-clip mean / variance normalisation over the clip's 409 real frames.
  - **(bm):** (b) with same-clip pairs masked out of the targets (weight 0, and excluded from the perplexity calibration). This is the fallback if both (a) and (b) exceed 50 %.
- Logged: `same_clip_mass` = each anchor's share of target mass on frames from its own clip (mean and p90).
- Dry run (job `c3_variants_dry`): 100 steps per variant. The choice rule is in RUNS.md Decisions (12-02 09:45).

## C4 design note: C2 + clip-level SAC on eGeMAPS-18

- **Loss:** L = CE_C2 (exactly as C2 it1) + λ_c · L_clipSAC.
- **Clip embedding:** a second forward pass on the **unmasked** clip, as mono SAC does. The 208 final-layer patch tokens (CLS excluded) are mean-pooled into e (768).
- **Fresh head:** Linear 768→768, LayerNorm, ReLU, Linear 768 → 5 × 128. This is mono SAC's projection head, giving one 128-d z per cue group.
  - Mono eg18 s1 got one embedding per group from cross-attention queries. Here a single pooled embedding is mapped to the 5 group embeddings by the head.
- **Cues:** eGeMAPS-18 from mono SAC eg18 s1 (`sac-ssamba src/sac/acoustic_features.py`). They are computed per clip on the reverberant mid channel (L + R) / 2, DC removed, by `dump_egemaps.py`. Normalisation is as in that run: (x − mean) / (3 std) with training-set stats, clamped to ±1.
- **Groups:**

| group | cues | dims |
|---|---|---|
| Prosody | f0_mean, f0_var, voiced_len | 3 |
| Vocal_Tract | formant_stats (mean and CoV of F1–F3) | 6 |
| Timbre | MFCC 1–4 mean over voiced frames | 4 |
| Voice_Quality | hnr, loudness_cov | 2 |
| Scene | centroid, flux, flux_cov | 3 |

- **L_clipSAC:** factorised CWCL (mono `sac_loss`), averaged over the 5 groups.
  - Per group: s_ij = cos(z_i, z_j) / τ; w_ij = exp(−(d_ij / σ_g)²), where d is the L2 distance between the group's normalised cues.
  - Per-anchor normalisation over j ≠ i.
- **σ / τ as eg18 s1:** **τ = 0.12**. σ_g = 1.0 × the **offline global median** distance of group g / √ln 2. The medians come from a seeded 2,000-clip training subsample (eg18_stats.json).
- **λ_c (gradient-share rule):** on the initial model, over 20 batches, r = ‖∇_enc L_clipSAC‖ / ‖∇_enc CE‖. Gradients are taken with respect to the shared encoder (`model.spec`) only, and λ_c = 0.5 / median r. The dry run measures it and writes `exp/_c4_clip_sac_rule.json`; the launcher passes it as `--clip-sac-lambda`.
- **Everything else as specobj_c2:** front end, data, 10 epochs, seed 1, from scratch. The config diff vs specobj_c2 allows only the new keys (`clip_*` and the trainer's newer `c3_*` / `k` / `mfcc_dir`).
- **Cost:** the second (unmasked) pass about doubles encoder compute per step.
