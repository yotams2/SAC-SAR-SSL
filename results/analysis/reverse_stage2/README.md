# Reverse stage 2: a speech-free spatial encoder by training, not by input

Yotam, 2026-12-01. **Status: approved 12-01 23:15 with changes (see "Approved plan"); step (a) running.**

## Approved plan (Yotam 2026-12-01 23:15)

- **(a) Eval only, now.** Precompute WavLM Base+ pooled L5 / L10 / L13 (mid channel) for train + val
  (`code/wavlm_pool.py`, job 23875467), then the room check: frozen TDOA / T60 / DRR / C50 / ABS on each layer, on each
  layer's residual after the 5 SAC cues, and on random-init WavLM L5 / L13 as the floor
  (`run_downstream --upstream wavlm`, `code/wavlm_spatial.py`, `scripts/evals/wavlm_roomcheck.sh`).
  If a layer carries room information (clearly better than random init on T60 or C50), only its residual is penalised;
  report how much room information the residual keeps.
- **(b) First training run: the fine-tune variant.** Start from ipd16_sac's encoder_final, 10 epochs, ipd16_sac's
  recipe + λ_h · Σ max(CKA, 0) to L5 and L13 (or their residuals), λ_h from the gradient-share rule measured on the
  init model (`scripts/rs2_dryrun.sbatch`, `scripts/launch_rs2.sh`). Launched as soon as (a) is clean and the config diff
  shows only `init_encoder`, `hsic_*` and `nepoch`. Go / no-go rule pre-registered in RUNS.md Decisions (2026-12-01).
- **(c)** Only if (b) works: propose the 30-epoch from-scratch run for the thesis.
- **(d) Scope of linear CKA.** Debiased linear CKA only penalises *linearly* readable dependence on the WavLM
  embedding. That matches our linear probes, but nonlinearly encoded speech can survive. If SC2 stays above the floor
  after (b), the next step is an RBF-kernel HSIC (median-heuristic bandwidth) on the same embeddings.

Note on the fine-tune init: ipd16_sac's latest.pth was pruned, so only encoder_final.pth exists. It holds the whole
AMBAModel (encoder + MPG / MPC heads) and the input statistics. The SAC projection head is re-initialised, and its cue
statistics are recomputed exactly as at a fresh start (same seed and batches). ipd16_sac's lr stayed at 4e-4 for all
30 epochs (the plateau scheduler never fired), so fine-tuning at 4e-4 continues the same recipe.

## Why

There are two ways to get a spatial-only encoder, and so far each fails on one side:

- **ipd16_sac** keeps log|L|. Its reverberation probes are good (T60 0.047, C50 0.39), but it carries speech
  (SC2 19.4, above Pilot A spectral's 14.8).
- **Interaural-only input (ipd3, A2)** removes the speech (SC2 5.0), but it also loses most of the reverberation
  information. Compared with ipd16_nosac, T60 goes 0.051 → 0.110 and C50 0.42 → 0.71.

Reverse stage 2 keeps the ipd16 input and its reverberation cues. During training, a dependence penalty against a
frozen speech model pushes the speech out of the encoder.

## Method

- **Spatial encoder.** Exactly ipd16_sac (`code/ssamba_spatial_pretrain.py`, input ipd16, MPG + MPC + SAC with signal
  cues at λ 0.02, unpaired-4s v1, bs 128). Add λ_h · max(CKA, 0):
  - CKA = debiased linear CKA (unbiased HSIC, `swap_pretrain.SwapPretrain.debiased_cka`, V2's code).
  - It is computed between the encoder's pooled embedding and a frozen speech model's pooled embedding of the same
    clip, at batch level.
  - The encoder embedding is the mean over patch tokens of the **unmasked** pass. This is the pass the SAC branch
    already runs, so there is no extra forward pass. It is also exactly what the frozen probes read.
- **Masking.** MPG and MPC each run their own masked forward pass. The HSIC term uses only the unmasked pass, and its
  target comes from the raw clip, so masking never touches the HSIC target.
- **Speech model.** WavLM Base+ (cached: `/scratch200/yotams2/hf`, `microsoft/wavlm-base-plus`) on the mid channel
  (L + R) / 2. The target is the mean over frames of a hidden layer. Layers, from the probe results in
  `analysis/spectral_diag` (binaural mid, frozen):
  - **L5:** the best SID layer (49.9, against 23.7 for the last layer).
  - **L13:** the best SC2 layer (77.1).
  - **L10:** the best ER layer (63.2).
  - **Proposal:** penalise CKA to L5 and L13 separately and sum the two terms. The alternative is one target, the mean
    of layers 5–13. Separate terms keep the speaker part from being diluted by the content layers.
- **Precompute instead of running WavLM in the loop.** The pretraining clips are fixed (`TarMicSigDataset` returns the
  stored 4.112-s clip, with no crop or augmentation), so each clip's WavLM embedding never changes.
  - Compute it once for the train (50,000) and val splits.
  - Cost: about 1 GPU-h, dominated by tar reads on /scratch200.
  - Storage: 768 values in fp16 per clip and layer, about 77 MB per layer for the train split, so about 230 MB for
    L5, L10 and L13.
  - The dataset must then return the clip index along with the signal, a small change.
- **HSIC weight.**
  - **Recommended:** the gradient-share rule already written for S2b. Run 300 steps at λ_h = 0 and log
    r = |∇CKA| / |∇(10·MPG)| on the encoder over steps 200–300. Set λ_h = 0.5 / median r, so the penalty gets about half
    the MPG gradient's norm. Code: `stage2_pretrain.grad_share` and `scripts/stage2_s2b_gate.sbatch`, to port.
  - **Fallback if CKA does not fall:** a 3-point sweep (0.3×, 1×, 3×) at 10 epochs.

## Risk to check first: WavLM embeddings also carry room information

WavLM on reverberant audio encodes reverberation as well; reverberation cost it about 8 SC2 points in spectral_diag.
Penalising CKA to a WavLM layer could therefore also remove T60/C50 information, which is what this design is meant to
keep.

**Cheap check before any training:** frozen T60 / DRR / C50 probes on the precomputed WavLM layers (eval only, using
the same data as the precompute).
- If a layer predicts T60 or C50 well, use the part of its embedding orthogonal to the room. Regress it on the
  signal-derived SAC spatial cues, which are unprivileged, and penalise CKA to the residual.
- Alternatively, choose the layer with the least room information among those with strong speech information.

## rs2seg / rs2segW and the WavLM R² diagnostic (Yotam 2026-12-02 12:45 / 13:55 / 15:00)

rs2 penalised linear CKA on clip-pooled embeddings; CKA fell ~97 % while SC2 stayed (speaker left, content stayed).
Two amendments, recorded in decisions.md: rs2seg adds a within-clip segment CKA term (256-ms encoder columns vs WavLM
L13 on the same windows, both centred by the clip mean); rs2segW replaces that term by a scale-invariant split-batch
ridge R², because linear CKA is variance-weighted and can be zeroed by shrinking a few high-variance directions.
The diagnostic (code/r2_wavlm_diag.py) measures held-out ridge R² of WavLM L13 from the frozen encoder, at segment
and clip level, next to the CKAs; results in exp/_r2diag/r2diag_2026-12-02.jsonl and decisions.md.

**The target for rs2segW is R² falling to the random-init floor, not to zero.** The random-init ipd16 encoder (same
architecture and front end, untrained, ipd16_sac's input statistics) still predicts part of WavLM L13 linearly,
because some of what WavLM carries (room, loudness, signal energy over time) is shared with any encoding of the same
waveform. That part is not speech content an unprivileged encoder should give up. Read rs2segW's R² against the floor
row, not against 0.

## Pass rule (draft, to fix before results land)

- **Speech:** SC2 within ~3 points and SID within ~2 points of the random-init ipd16 floor (3.1 / 9.1). Same readout as
  ipd16_sac (current probe, fp32).
- **Spatial:** TDOA within ±0.3 of 1.31; T60, DRR, C50 and ABS each no more than ~20 % worse than ipd16_sac
  (T60 ≤ 0.056, DRR ≤ 1.88, C50 ≤ 0.47, ABS ≤ 0.061). Frozen, lineareval R8, as every spatial row.
- **Also report:** debiased CKA to each WavLM layer on held-out val clips, before (ipd16_sac, ipd16_nosac) and after;
  ER; and the 1.5-point rule for any comparison between arms.

## Cost

| Item | GPU-h |
|---|---|
| WavLM precompute (+ room check on WavLM layers) | ~1 (+ ~0.5) |
| 300-step weight-rule run | ~0.6 |
| 10 ep (3,900 steps at 6–8 s/step, L40S / A100; the HSIC term adds ~nothing) | ~6.5–9 |
| 30 ep (11,700 steps) | ~20–26, plus preemption overhead |
| Evals per run: 2 spatial jobs (5–8 h each, nice 100) + speech probes (~0.3) | ~10–16 |

Cheaper alternative: fine-tune ipd16_sac for 10 epochs with the penalty added, instead of training from scratch. This
asks a different question (can speech be removed after the fact?) but costs about 7 GPU-h.

## What exists and what is new

- **Exists:**
  - ipd16_sac trainer and launch / eval chain (`ssamba_spatial_pretrain.py`, `scripts/evals/interaural.sh` pattern).
  - Debiased CKA (`swap_pretrain.SwapPretrain.debiased_cka`).
  - Gradient-share logging and the λ gate (`stage2_pretrain.grad_share`, `scripts/stage2_s2b_gate.sbatch`).
  - Speech probes (`pretrain_probe.py --input_repr ipd16`).
- **New:**
  - `code/wavlm_pool.py`: precompute per-layer pooled embeddings, indexed like the tar split.
  - `--hsic-target <npy>[,<npy>]` and `--hsic-lambda` in `ssamba_spatial_pretrain.py`. The dataset returns the index;
    log `cka_<layer>`.
  - The weight gate, ported.
  - A launcher with dry run and config diff against ipd16_sac (only `hsic_*` may differ).

## Related work

- **ReBias** (Bahng et al., ICML 2020): learns de-biased representations by minimising HSIC against a model that is
  "biased by design". Here, the frozen WavLM plays the biased model and speech is the bias.
- **Learn2Diss** (Krishna & Ganapathy, 2024): disentangles two speech SSL encoders (frame-level vs utterance-level) by
  minimising mutual information between them.
