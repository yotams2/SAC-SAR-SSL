# Is "30 epochs is too few" why our frozen probes are weak?

Question and pre-registered rules: `results/decisions.md`, 2026-12-05 16:36 (Yotam). Analysis only. No training was run.
No GPU work was run: the 25 eval-only §4 jobs were cancelled before they started (Yotam 12-05 17:15; see §4).

Files in this folder:
- `loss_curves.py`: §2. Writes `loss_curves.{md,json}` and `fig_val_loss.png`.
- `inventory_link.py`: §1 and §3. Writes `inventory.{md,json}`, `probe_link.json`, `fig_metric_vs_steps.png` and `fig_loss_vs_probe.png`.
- `run_analysis.sbatch`: runs both scripts as a CPU job. Never run them on the 1 GB Jupyter node, which they can crash.
- §4 eval launcher (never run): SAC-SAR-SSL `scripts/evals/training_length_ckpts.sh`.

## Verdict: **UNCLEAR** under the pre-registered rule

The rule has two halves. The first half points to saturation and the second points to under-training. Neither verdict's conditions are fully met.

- **UNDERTRAINED-LIKELY fails on its first clause.** No 30-ep run improved its val loss by ≥ 3 % over its last 5 epochs. The best was +0.47 % (ipd3_sac); 0 of 8 runs qualify.
  The second clause is met: the 10 → 30-ep probe gains are large in two recipe families.
  - ipd16 (constant LR, so the epoch-10 snapshot is a 10-ep run of the same recipe): T60 improves by 26.6 % (SAC arm; 0.0646 → 0.0474) and 24.0 % (no-SAC arm; 0.0676 → 0.0514).
  - Pilot C (separate 10-ep and 30-ep runs): SC2 +4.4, C50 −13.6 %, DRR −9.3 %.
- **SATURATED fails on its LR clause.** All 8 runs improved by less than 1 % over the last 5 epochs. But none had ≥ 2 LR reductions:
  - The five ssamba spatial runs (ipd16 ×3, ipd3 ×2) trained at a constant 4e-4 for all 30 epochs. ReduceLROnPlateau never fired because the val loss fell a little every epoch.
  - The three joint runs (C30, V1b-A′-noanc 30 s1/s2) used a cosine schedule that annealed to 1 % of peak by design. They had no plateau reductions.

  Even if the cosine annealing counted as "≥ 2 reductions", only 3 of 8 runs would qualify, and the rule needs most of them.

Read plainly: the loss is nearly flat, but the probes kept moving between epochs 10 and 30, and the loss hardly predicts the probes (§3). So the loss curves can't tell us whether more steps would help.

## §1 Inventory: runs that exist in a short and a long version, or at two data sizes

"n/r" = not read (the §4 reads were cancelled). Full table: `inventory.md`, one row per checkpoint with steps, batch, clips, samples seen, audio-hours seen, val loss and all 8 probes. Plot: `fig_metric_vs_steps.png`.

All rows use batch 128 and 4.112-s clips. The 1× set is 50,000 clips (57.1 h rendered from 23.4 unique hours of WSJ0). Paired v2 is 48,000 clips. The 2× set is 100,000 clips (114 h rendered, 46.6 unique hours of speech).

| family (schedule) | short → long | steps | audio-h seen | TDOA | T60 | DRR | C50 | ABS | SC2 / SID / ER |
|---|---|---|---|---|---|---|---|---|---|
| ipd16 no-SAC (const LR) | ep10 → ep30 | 3,900 → 11,700 | 570 → 1,711 | 2.51 → 2.43 | 0.068 → 0.051 | n/r → 1.56 | n/r → 0.42 | n/r → 0.049 | n/r → 19.1 / 15.7 / 49.5 |
| ipd16 SAC (const LR) | ep10 → ep30 | 3,900 → 11,700 | 570 → 1,711 | 1.43 → 1.31 | 0.065 → 0.047 | n/r → 1.57 | n/r → 0.39 | n/r → 0.051 | n/r → 19.4 / 13.0 / 51.3 |
| ipd16 SAC-shuffled | ep10 → ep30 | 3,900 → 11,700 | 570 → 1,711 | n/r → 2.32 | n/r → 0.052 | n/r → 1.60 | n/r → 0.415 | n/r → 0.050 | n/r → 20.4 / 16.2 / 50.1 |
| ipd16 1× → 2× at matched steps (no-SAC) | 30 ep 1× → 15 ep 2× | 11,700 → 11,715 | 1,711 → 1,713 | 2.43 → 2.46 | 0.051 → 0.050 | 1.56 → 1.64 | 0.42 → 0.44 | 0.049 → 0.052 | 19.1/15.7/49.5 → 21.4/17.7/50.4 |
| ipd16 1× → 2× at matched steps (SAC) | 30 ep 1× → 15 ep 2× | 11,700 → 11,715 | 1,711 → 1,713 | 1.31 → **1.05** | 0.047 → 0.056 | 1.57 → 1.54 | 0.39 → 0.42 | 0.051 → 0.050 | 19.4/13.0/51.3 → 20.2/9.0/51.3 |
| ipd3 SAC / no-SAC (const LR) | ep10 → ep30 | 3,900 → 11,700 | 570 → 1,711 | n/r → 2.45 / 2.13 | n/r → 0.101 / 0.110 | n/r → 1.65 / 1.71 | n/r → 0.72 / 0.71 | n/r → 0.055 / 0.054 | n/r → 7.1/0.7/40.5 · 5.0/0.0/38.3 |
| Pilot C (cosine) | 10-ep run → 30-ep run | 3,750 → 11,250 | 548 → 1,645 | 2.38 → 2.47 | 0.067 → 0.070 | 1.40 → 1.27 | 0.45 → 0.39 | 0.066 → 0.075 | 19.4/43.6/54.1 → 23.8/45.9/55.9 |
| Pilot C, inside the 30-ep run | ep10 / ep20 (mid-cosine) | 3,750 / 7,500 | 548 / 1,097 | n/r | §4 | n/r | §4 | n/r | §4 |
| V1b-A′-noanc (cosine), 2-seed mean | 10-ep → 30-ep | 3,750 → 11,250 | 548 → 1,645 | 1.29 → 1.36 | 0.092 → 0.089 | 1.49 → 1.41 | 0.56 → 0.57 (s1 only at 10 ep) | 0.072 → 0.075 | 23.4/45.2/– → 23.6/46.0/54.6 |
| Spectral C2 (cosine) 1× → 2× | 10 ep 1× → 5 ep 2× | 3,900 → 3,905 | 570 → 571 | (leakage) | | | | | 28.4/38.6/53.1 → 28.7/36.4/53.7 |
| Spectral C4 (cosine) 1× → 2× | 10 ep 1× → 5 ep 2× | 3,900 → 3,905 | 570 → 571 | (leakage) | | | | | 32.2/42.3/54.5 → 29.8/38.9/53.9 |

Notes:
- The ipd16 epoch-10 TDOA/T60 reads (11-13) and the final reads (11-14) were made with the same eval code. `eval_ep10.pth` is byte-identical to `encoder_epoch10.pth`.
- Spectral runs also keep epoch-2 and epoch-5 snapshots (10-ep cosine runs). They are not 30-ep runs, so they were not probed.
- The mono SSAMBA `amba` family (sac-ssamba; LibriSpeech clean-100 + clean-360, 132,553 utterances, about 464 h) exists only at 10 ep. It appears in §5 only.

## §2 Loss curves (`loss_curves.md`, `fig_val_loss.png`)

| run | schedule / LR cuts | val Δ last 5 ep | val Δ last 10 ep | train Δ last 5 ep | val − train gap, ep10 → end | better fit (AIC / hold-out) | val at 2× / 5× / 10× steps (power law, 95 % band) |
|---|---|---|---|---|---|---|---|
| ipd16_nosac | const 4e-4, 0 cuts | +0.34 % | +1.05 % | +0.93 % | +0.32 → +0.54 | power / power | 9.37 / 9.27 / 9.23 (final 9.48; −2.7 % at 10×) |
| ipd16_sac | const, 0 | +0.35 % | +0.91 % | +0.91 % | +0.31 → +0.53 | power / power | 9.49 / 9.42 / 9.38 (final 9.59; −2.2 %) |
| ipd16_sacshuf | const, 0 | +0.34 % | +0.99 % | +0.92 % | +0.32 → +0.54 | power / power | 9.50 / 9.42 / 9.38 (final 9.60) |
| ipd3_nosac | const, 0 | +0.43 % | +0.62 % | +0.78 % | −0.01 → +0.09 | power / power | ≈ final (12.80); fits flat |
| ipd3_sac | const, 0 | +0.47 % | +1.19 % | +1.29 % | +0.02 → +0.32 | degenerate fit (L∞ < 0) | not usable: the curve bends down again after about step 5k |
| pilotC30_v2r | cosine to 1 %, 0 plateau cuts | +0.19 % | +0.84 % | +0.40 % | +0.01 → +0.13 | power / power | 6.97 / 6.94 / 6.93 (final 6.99) |
| v1bA30noanc s1 / s2 | cosine to 1 %, 0 | 0.00 / 0.00 % | +0.09 / +0.06 % | +0.24 / +0.25 % | −0.07 → +0.08 / −0.05 → +0.08 | power / power | 6.52 / 6.52 at 10× (final 6.55 / 6.54) |
| ipd16_nosac_2x (15 ep) | const, 0 | +1.09 % | +3.48 % | +1.64 % | +0.12 → +0.17 | power / power | 9.33 / 9.25 / 9.21 (final 9.42) |
| ipd16_sac_2x (15 ep) | const, 0 | +1.37 % | +4.13 % | +1.88 % | +0.10 → +0.15 | power / power | 9.42 / 9.34 / 9.31 (final 9.51) |
| specobj_c2_2x / c4_2x (5 ep) | cosine to 1 % | (5 points only) | | | −0.10 / −0.11 | power / exp | C2 2.98 at 10×, C4 3.38 (final 3.08 / 3.49) |

Notes on the fits:
- **Fits.** Both models have an irreducible term: L = L∞ + b·s^−α (power law) and L = L∞ + b·e^(−s/τ) (exponential). The 95 % band comes from 2,000 parameter draws from the fit covariance. A hold-out check fits the first two thirds of the epochs and predicts the rest.
  - The power law wins on both AIC and hold-out RMSE in every 30-ep run. The exponential plateaus too early.
  - For the cosine runs, extrapolating is formally meaningless: a longer run would use a different schedule, and the flat end of these curves partly reflects LR → 0.
- **Per term.** The total spatial val loss is 10·MPG + MPC (+ 0.02·SAC), and the 10·MPG part is almost flat (last 5 ep: +0.08 %). The MPC term still improves 1.5–1.9 % per 5 epochs in the ipd16/ipd3 runs. Even per term, no run reaches 3 %. The single exception is pilotC30's spec_mpc, at +3.4 %.
- **Generalisation gap.** In the ipd16 runs the train loss falls about 3× faster than the val loss over the last 5 epochs (−0.9 % vs −0.35 %). The val − train gap grows from +0.31 at epoch 10 to +0.53 at epoch 30. Training longer on the 1× set (57 h of rendered audio) increasingly fits the training clips. At the same step count, the 2× runs' gap is +0.15: more data roughly halves overfitting. Their val loss is also lower (recon 9.42 vs 9.48–9.50), yet the probes did not improve (§1; 2× readout: DATA HELPS FAIL).

## §3 Does val loss predict the probes? Weakly or not at all

Numbers: `inventory.md` (bottom table) and `probe_link.json`. Plot: `fig_loss_vs_probe.png`. The ipd16 loss is the reconstruction part only (10·MPG + MPC), so the SAC and no-SAC arms are comparable. The C and ipd3 families have too few points (the §4 reads were cancelled).

- **ipd16 family** (n = 7 for TDOA/T60, 5 for the others). Spearman ρ between val loss and MAE: TDOA +0.14, T60 +0.54, DRR −0.10, C50 −1.00, ABS −0.10. Three of five have the wrong sign, and none is significant.
  - The clearest single case: ipd16_sac and ipd16_nosac reach the same reconstruction val loss (9.50 vs 9.48) yet differ 1.9× on TDOA (1.31 vs 2.43).
  - The two 2× runs have the lowest val loss in the family (9.42), yet sac_2x's T60 (0.056) is worse than 1× ipd16_sac's (0.047).
- **Spectral CE family** (C2 / C4 / C4p, 2 seeds each, n = 6). Val CE spans only 2.965–2.975, while SC2 spans 27.9–32.9. ρ is −0.09 (SC2) and −0.26 (SID, ER). The C4 gain over C2 (+3.8 SC2 / +3.7 SID) is invisible in the loss.
- **V1b-A′-noanc** (n = 4): ρ is −1.00 for TDOA (wrong sign), +1.00 for DRR, +0.8 for T60, and ±0.4 for SC2 / SID.

Conclusion: across runs, val loss does not order the probes. The per-run curves are flat (§2) while probes moved between epochs 10 and 30 (§1). So the extrapolated loss gain (−2 to −3 % at 10× the steps, power law) says little about what longer training would do to the probes. Only probe-vs-epoch points could answer that, and those reads were cancelled (§4).

## §4 Intermediate checkpoints: NOT RUN (cancelled, Yotam 12-05 17:15)

The intermediate checkpoints for the 30-ep runs were found and kept, but never probed.

Checkpoints that exist, now pinned in `sac-ssamba/scripts/backup/keep.txt` so pruning never touches them:
- **Epoch 10** of ipd16_nosac, ipd16_sac, ipd16_sacshuf, ipd3_sac and ipd3_nosac.
- **Epoch 10 and 20** of pilotC30_v2r (spatial and spectral encoders).
- **Best-val checkpoints** of V1b-A′-noanc 30 s1 (epoch 27) and s2 (epoch 23).

The ipd16 epoch-2/5/20 snapshots and best_encoder files had been pruned on 11-27 and were never backed up.

The 25 eval-only jobs (23920063–23920087, nice 100; launcher `scripts/evals/training_length_ckpts.sh`) were **cancelled while still pending**, so no reads exist. Yotam's reasons:
- they cannot change the verdict, which rests on the training logs plus the existing 10 → 30-ep probe gains;
- longer training is not being pursued;
- the GRAM-T headroom check takes priority.

As a result, the §1 cells marked "§4" stay empty, and §3 has no points for the C or ipd3 families.

## §5 Compute and data: ours vs the references

| model | steps | batch | samples seen | unique audio | audio-h seen | frozen SC2 / SID / ER (our protocol) |
|---|---|---|---|---|---|---|
| ours, 1× spatial / spectral, 10 ep | 3,900 | 128 × 4.1 s | 0.50 M | 57 h rendered (23.4 h unique WSJ0) | 570 | spectral C4 32.2 / 42.3 / 54.5 (2-seed mean); C2 28.4 / 38.6 / 53.1 |
| ours, 1× spatial, 30 ep | 11,700 | 128 × 4.1 s | 1.50 M | 57 h (23.4 h unique) | 1,711 | ipd16_sac 19.4 / 13.0 / 51.3 (spatial encoder) |
| ours, joint paired v2, 30 ep | 11,250 | 128 × 4.1 s | 1.44 M | 55 h | 1,645 | C30 spectral 23.8 / 45.9 / 55.9 |
| ours, 2× (spatial 15 ep / spectral 5 ep) | 11,715 / 3,905 | 128 × 4.1 s | 1.50 M / 0.50 M | 114 h (46.6 h unique) | 1,713 / 571 | sac_2x 20.2 / 9.0 / 51.3; C4_2x 29.8 / 38.9 / 53.9 |
| ours, mono SSAMBA `amba` (sac-ssamba), 10 ep | about 20.7 k | 64 × 10.24 s | about 1.33 M | 464 h (LibriSpeech clean-100 + 360) | about 3,770 | (clean-mono numbers in RUNS.md) |
| **official SSAMBA base** (estimate, upper bound) | ≤ about 360 k | 64 × 10 s | ≤ about 23 M | AudioSet-2M about 5,500 h + LibriSpeech 960 h ≈ 6,500 h | ≤ about 64,000 | base_250: binaural mid **34.5 / 31.0 / 58.0**; clean mono **44.9 / 32.7 / 55.9** |
| **GRAM-T** (binaural-frame) | 500 k | 96 clips × 16 random 2-s crops | 48 M clips (768 M crops) | AudioSet about 5,500 h, rendered into simulated binaural scenes (+ WHAMR noise) | about 133,000 (clips) / about 427,000 (crop-seconds through the encoder) | **71.2 / 62.4 / 62.9** |
| **WavLM Base+** | 1 M (text) or 1.2 M (Table VII) | 350 s | n/a | 94,000 h | about 97,000–117,000 | best layer **77.1 / 49.9 / 63.2** |

How these were derived:
- **Official SSAMBA.** Paper: ≤ 10 ep, batch 64, 10-s clips, early stopping after 3 evals without val improvement. About 2.28 M clips / 64 = about 36 k steps per epoch. The real stopping point is unknown, so these are upper bounds.
- **GRAM-T.** From the released config (`configs/base.yaml`, `trainer/default_trainer.yaml`, `data/audioset.yaml`) and `src/model/GRAMT.py`: each of the 96 clips per step yields 16 random 200-frame crops.
- **WavLM Base+.** arXiv 2110.13900, §V-A and Table VII. The paper gives two different step counts.

**Would more data at our scale close the gap? Unlikely.**
1. Official SSAMBA has about 37× our 30-ep audio-hours seen and about 100× our unique audio. On binaural-mid it lands at our level on SC2 (34.5 vs C4's 32.2) and below us on SID (31.0 vs 42.3).
2. GRAM-T saw the same order of data as SSAMBA: AudioSet, about 2–7× more seen. Yet it is 37 SC2 points and 31 SID points above SSAMBA on the same probes.
3. Our own 2× check, at matched steps, did not help either. Spatial DATA HELPS failed (only the SAC arm's TDOA improved). Spectral DATA HELPS failed for both arms.

So most of the gap to GRAM / WavLM is not explained by steps or data volume at the scales we can afford. It points to objective, architecture and front end (32 kHz log-mel, ViT + MW-MAE decoder, naturalistic scenes with noise, 2-s context).

Caveat: the SSAMBA comparison is cross-protocol for the official model (10.24-s clean window vs our 8-s simulated clips, level normalisation, input stats). Its binaural-mid SID advantage had a different, untested cause (decisions 12-02 19:34).

## §6 GRAM weights availability (listing only; nothing downloaded)

The cluster reaches both huggingface.co (API 200) and api.github.com (200).

| where | item | variant | licence | size | notes |
|---|---|---|---|---|---|
| HF labhamlet | `gramt-binaural-frame` | GRAM-T, Transformer, binaural, patch 2 × 16 mel × 8 frames | MIT | model.safetensors 445.9 MB | **Already in our HF cache** (`/scratch200/yotams2/hf`, rev ec039f2). HF main d516a73 (11-27) only adds a `loudness_normalise` flag to the feature extractor; weights unchanged. |
| HF labhamlet | `gramt-binaural-time` | GRAM-T, binaural, patch 2 × 128 mel × 2 frames | MIT | 446.1 MB | not cached |
| HF labhamlet | `gramt-mono` | GRAM-T mono | MIT | 445.3 MB | |
| HF labhamlet | `AudioSphere` | GRAM-T ambisonics (4-ch) | MIT | 449.2 MB | |
| GitHub labhamlet | `GRAM-T` | pretraining code (`train.py`, hydra configs, data modules, masking, MW-MAE model) + HEAR / SELD fine-tuning | CC-BY-4.0 | 4.3 MB | released |
| GitHub labhamlet | `GRAM-M` | Mamba variant: code only | CC-BY-4.0 | 2.3 MB | **weights not released** (README: "Pre-trained can be downloaded from XXX") |

There is no "GRAM-B" model under that name. The binaural GRAM is GRAM-T binaural-frame (or -time); the Mamba GRAM-M has no weights.

**What fine-tuning GRAM-T binaural-frame with an extra loss term would need in our code:**
- **Checkpoint contents.** The checkpoint holds the full masked autoencoder, read from the safetensors header (no download):
  - encoder 85.2 M (ViT-B, 12 × 768);
  - MW-MAE decoder 25.3 M (8 × 512, window sizes 2/5/10/25/50/100/0/0);
  - patch_embed Conv[768, 2, 16, 8];
  - mask_token, decoder_pos_embed and spec_pred head.

  Total 111.4 M. So the MAE objective can be continued, not only the encoder fine-tuned.
- **Front end.**
  - Resample our 16-kHz clips to 32 kHz.
  - Apply one RMS gain for both ears (−14 dBFS, which keeps the ILD).
  - Compute a 2-channel 128-bin log-mel with n_fft 1024 and hop 320 (10 ms).
  - Cut 2-s chunks of 200 frames → 8 × 25 = 200 patches per chunk, then apply per-chunk LayerNorm.

  Our `sac-ssamba/src/gramt_wrapper/gramt_encoder.py` already does all of this, and SAC-SAR-SSL `code/gramt_spatial.py` uses it.
- **Loading.**
  - The encoder loads via `AutoModel.from_pretrained('labhamlet/gramt-binaural-frame', trust_remote_code=True)`, already used for our GRAM-T rows.
  - For the MAE loss, the HF wrapper only exposes `get_audio_representation`. The masking and decoder forward (`src/model/GRAMT.py` + `src/masking`) would come from the GRAM-T repo: GRAM's masking is 160 of 200 patches, with 16 crops per clip.
- **Original recipe, for reference.** AdamW, lr 2e-4, betas 0.9 / 0.95, wd 0.01, bf16-mixed, 1 GPU, batch 96 clips × 16 crops.
- **Rough cost.** This is an estimate, not measured.
  - Per 2-s crop, with 40 visible tokens through the encoder and 200 through the decoder: about 17 GFLOP forward, about 50 GFLOP forward + backward.
  - At their full batch (1,536 crops) that is about 80 TFLOP per step, roughly 1 s per step on an L40S at 30–40 % bf16 utilisation.
  - Memory is dominated by activations. The authors fit the full batch on one GPU with bf16 + compile. On our 48-GB L40S, start at about 32 clips × 16 crops.
  - An extra clip-level loss (e.g. SAC) on unmasked embeddings needs a full 200-token encoder pass, about 5× the masked encoder cost. Budget about 2× the step time.

## Takeaways

1. **The loss is nearly flat, but that is not evidence of convergence.** Every 30-ep run's val loss improved by under 0.5 % over its last 5 epochs, and the power-law fits put another 10× the steps at only −2 to −3 %. But the spatial runs never reduced their LR (constant 4e-4) and the joint runs were cosine-annealed by design, so the pre-registered verdict is **UNCLEAR**.
2. **The probes kept improving when the loss barely moved,** and val loss does not order the probes across runs (§3). So loss curves can't answer "would 100 epochs help?". The §4 epoch reads that could give direct evidence were cancelled, since longer training is not being pursued.
3. **Training longer on the same 57 h mostly fits the training set.** In ipd16 the val − train gap grows from +0.31 to +0.53 between epochs 10 and 30. Doubling the data halves that gap at the same step count, but it did not improve the probes.
4. **Data scale alone is not what separates us from the references.** Official SSAMBA, with about 37× our audio seen, is only at our level. GRAM-T, at similar data scale to SSAMBA, is 30–37 points better on SC2 / SID. The gap points to objective, front end and architecture, not epochs.
5. **Fine-tuning GRAM-T is a low-cost option to evaluate.** Its binaural-frame weights (MIT, encoder + decoder) are already in our cache and our front end already reproduces its extractor. Continuing its MAE objective with an extra loss term needs the repo's masking and decoder code and roughly 1–2 s per step on one L40S. No download or launch without Yotam's go.
