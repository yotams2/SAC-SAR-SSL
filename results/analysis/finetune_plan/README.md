# Fine-tuned comparison: plan and cost (Yotam 2026-12-05 21:00; PLANNING ONLY)

Question for Bracha: once the unfairness of frozen probes is removed, can an SSAMBA backbone trained on our data compete with GRAM-T?
15 runs, one seed each:
- ipd16_sac_2x on TDOA / T60 / C50.
- C4 s1 and official SSAMBA base_250 on SC2 / SID / ER.
- GRAM-T binaural-frame on all six tasks.

Nothing has been launched. Only timing benchmarks ran.

## 0. Already exists: spatial fine-tuned numbers (old SAR-SSL recipe, R8)

Old recipe: `run_downstream.py --ds-trainmode finetune`, 800 training clips (R8), batch 8, 20 epochs, Adam re-created every epoch, constant LR, best of {1e-3, 1e-4} chosen on val. About 10 min per LR per task. Test MAE, fine-tuned / frozen:

| encoder | TDOA | T60 | C50 |
|---|---|---|---|
| ipd16_sac 1× (`pre_sac_final`) | 0.230 / 1.31 | 0.049 / 0.047 | 0.63 / 0.39 |
| ipd16_nosac 1× (`pre_nosac_final`) | 0.261 / 2.43 | 0.050 / 0.051 | 0.59 / 0.42 |
| GRAM-T binaural-frame (`gramt_bf`) | 2.65 / 2.94 | 0.095 / 0.070 | 0.41 / 0.40 |

How to read the table:
- On TDOA, fine-tuning gives a very large gain for ipd16 and a small one for GRAM-T. GRAM-T's input has no phase: only the two log-mel magnitude channels reach it.
- Fine-tuning makes some numbers worse than frozen: ipd16 C50 (0.63 vs 0.39) and GRAM-T T60 (0.095 vs 0.070). This points to a recipe problem (optimizer reset every epoch, no warm-up, LR too high), not to the encoders. A proper recipe is still needed.
- ipd16_sac_2x has never been fine-tuned. Its frozen numbers are TDOA 1.05 / T60 0.0556 / C50 0.423.

## 1. Feasibility per model

| model | what exists | what is missing | implementation |
|---|---|---|---|
| ipd16_sac_2x (spatial) | SAR-SSL finetune path runs today (`ssamba_spatial_snapshot_eval.sbatch <ckpt> <label> finetune`) | AdamW with persistent state, warm-up + cosine, behind a flag in `learner.py` / `run_downstream.py` | 2–3 h |
| GRAM-T (spatial) | the same path (`--upstream gramt`), already ran (`gramt_bf`) | the same flag | included above |
| GRAM-T (speech) | `run_amba.py --model_size gramt` (SC2, run frozen only); s3prl gramt upstream (frozen, weighted sum) | the shared speech script below, for one protocol across all models | included below |
| C4 s1 (speech) | loader `stage2_spatial.load_stage2_spec`; probe front end + windowing | no fine-tuning path. Fixed 416-frame window (4.16 s): train on 4.112-s crops, test by averaging windows as the probe does | ~0.5 day, inside the shared script |
| official base_250 (speech) | SSAMBA's own fine-tune constructor (`AMBAModel(pretrain_stage=False, ...)`, passing `img_size` as `run_amba.py` does; checked by the benchmark) and its SC2 recipe | SID / ER fine-tuning (s3prl only has the frozen upstream) | inside the shared script |
| shared speech script | probe draws (SC2 full split, SID-200, ER fold 1) | new `ft_compare.py`: manifests → local disk staging → AdamW / cosine / warm-up → val selection → test on the probe query sets → results hook | ~1 day including dry runs |

**Total implementation: about 1–1.5 days**, mostly the speech script plus dry runs.

**Staging is required.** Reading from /scratch200 measured 0.09–0.16 s per file. With one loader worker that is about 2.6 h of reading per SC2 epoch, against about 9–15 min of GPU compute. Each job must first copy its data to node-local /tmp, as the spatial evals already do. Sizes: SC2 ≈ 11 GB, SID-200 ≈ 11 GB, ER ≈ 1 GB.

**Data per task:**
- SC2: all 84,843 binaural pretrain clips; val = preval (9,981); test = the probe query set (pretest).
- SID: the probe's 200 speakers. All of them are in the training stage, by construction (eligibility needs ≥ 8 train utterances; about 107 per speaker on average). Training uses all ≈ 21.4k of their pretrain utterances in a 200-way head. Val = 2 utterances per speaker held out of train (preval does not cover every speaker). Test = the probe's 800 queries.
- ER: fold-1 train (4,446; 3,556 + 890 in the binaural manifests); test = Session 1 (1,085), the probe query set.
- Spatial: see the R8 vs R256 choice in §3.

**Clip length for SID / ER.** Train every model on 4.112-s random crops, and test on full utterances (windows, at most 10.24 s, as in the probe). For official SSAMBA this departs from its native 10.24-s window, which costs 2.6× more (46 vs 120 clips/s).

**Label budget.** SID fine-tuning sees about 107 labelled utterances per speaker; the frozen probe sees 8. To separate "fine-tuning helps" from "more labels help", add a cheap control: a frozen linear head trained on the same full set (GPU-minutes, embeddings only). Recommended.

## 2. Measured cost per training step (synthetic inputs, full step: forward + head + backward + AdamW)

Jobs 23924804 (RTX 6000 Ada: ipd16, C4, reads) and 23924985 (L40S: official SSAMBA, GRAM-T). Code: sac-ssamba `scripts/diag/ft_bench.{py,sbatch}`. Peak memory is in GB; all losses were finite.

| model / input | tokens | fp32 clips/s (batch, peak GB) | bf16 clips/s |
|---|---|---|---|
| ipd16_sac_2x, 4 ch 256×256 | 256 | 85 (bs 32, 11.2) | 143 |
| C4, 128×416 | 208 | 95 (bs 32–128, 9.5–33.6) | 170 |
| official, 128×128 stride 10 (SC2 recipe) | 144 | 160 (bs 128, 24.0) | 258 |
| official, 128×416 | 208 | 120 (bs 32–64, 9.5–17.3) | 205–214 |
| official, 128×1024 (native) | 512 | 46 (bs 16–32, 11.0–20.7) | 79–80 |
| GRAM-T, 1 s (1 chunk) | 25×8 | 210 (bs 64–128, 9.6–17.7) | 490–520 |
| GRAM-T, 4.112 s (3 chunks) | — | 72 (bs 32–64, 13.7–26.0) | 183–188 |
| GRAM-T, 10.24 s (6 chunks) | — | 36 (bs 16–32, 13.7–26.0) | 94–97 |

**Precision.** The estimates below use **fp32**. The probes are fp32-only, because pretrained encoders gave NaNs under fp16 (11-17). bf16 is about 1.6–2.5× faster and stayed finite over these few steps; using it would need a short check on a real run first.

**GPU type.** The cards were RTX 6000 Ada / L40S. An A100 should be similar or faster, so the numbers are a conservative guide. Each run fits on one GPU; memory is ≤ 34 GB at the batch sizes above.

## 3. Per-run cost

Each estimate is compute time plus 30 % for val/test passes, startup and staging. Spatial R8 uses 20 epochs; R256 uses 10. SC2 uses 10 epochs (SSAMBA's recipe uses 30: see the notes under the totals). SID and ER use 30 epochs.

**Full runs, GPU-h:**

| task | ipd16_sac_2x | C4 | official | GRAM-T |
|---|---|---|---|---|
| TDOA, R8 (800 clips) / R256 (25.6k) | 0.15 / 1.1 | – | – | 0.15 / 0.5 |
| T60, R8 / R256 | 0.15 / 1.1 | – | – | 0.15 / 1.3 |
| C50, R8 / R256 | 0.15 / 1.1 | – | – | 0.15 / 1.3 |
| SC2, 85k × 10 ep | – | 3.2 | 1.9 | 1.5 |
| SID-200, 21.4k × 30 ep, 4-s crops | – | 2.4 | 1.9 | 3.2 |
| ER fold 1, 4.4k × 30 ep | – | 0.5 | 0.4 | 0.7 |

**LR sweep (3 values):**
- Spatial: per task, on R8; all 3 LRs run in full there (cheap), with the best chosen on val: +1.8 GPU-h.
- Speech: per model on SID only, 6 epochs per LR (20 % of the schedule). The chosen LR is reused for SC2 and ER: +4.5 GPU-h.

| plan | GRAM-T + SSAMBA full runs | sweep | **total** |
|---|---|---|---|
| **A (recommended)**: spatial R8, SC2 10 ep, sweep as above | 16.6 | 6.3 | **≈ 23 GPU-h** |
| A + spatial on all 256 rooms (R256) | 22.1 | 6.3 | ≈ 28 GPU-h |
| A + SC2 at SSAMBA's 30 ep | 29.8 | 6.3 | ≈ 36 GPU-h |
| A in bf16 (after a NaN check) | — | — | ≈ 12–14 GPU-h |

**R8 vs R256 (spatial).** R8 is the label set of the frozen tables and of the existing fine-tuned rows, so frozen and fine-tuned numbers line up directly. R256 is "fine-tune on everything" and would also need a frozen R256 row (one more lineareval per model, ~1 GPU-h each) to stay comparable. Recommend R8.

**SC2 epochs.** Fine-tuned SC2 is usually near its ceiling by about 10 epochs (mono amba reached 97.4 % at 30). 10 epochs plus val selection is the cheaper defensible choice. If the val curve is still rising at epoch 10, extend that run only.

## 4. ETA

**Queue (sacct, 11-28 → 12-04).** Waits were seconds to about 40 min (this evening: 34 min and ~10 min). 4–6 of our GPU jobs often ran at once; there is no job cap.

**Wall clock after go:**
1. Implementation + dry runs: about 1–1.5 days.
2. Sweep phase: about 1 h, with all ~15 sweep jobs in parallel.
3. Full phase: about 3.5 h, set by the longest run (C4 SC2 ≈ 3.2 h), with 4–6 in parallel.
4. Allow about 1 h of queue waits per phase.

That is about 7 h of runs, starting once the code is ready.

**Earliest date.** With a go on Sun 12-06 morning: code and dry runs Sun → Mon 12-07, runs Mon evening/night, **results Tue 12-08 morning**. The spatial half alone could be ready Mon 12-07 (old pipeline + optimizer flag).

## 5. Cheaper fallbacks

| fallback | GPU-h | what it gives up |
|---|---|---|
| **B: no LR sweep.** One LR per model family (SSAMBA 2.5e-4-style for Mamba, a GRAM-style value for GRAM-T), SC2 5 ep, SID 15 ep, spatial R8 with SAR-SSL's own 2-LR selection | ≈ 10.5 | LR is not tuned per model, so the comparison can favour whichever model the LR suits (the Transformer and Mamba optima differ). SC2 / SID may be under-trained. |
| **C: spatial only, no new code.** ipd16_sac_2x through the existing SAR-SSL finetune path (old recipe, R8, 2 LRs), plus the existing GRAM-T and ipd16_sac 1× fine-tuned rows | ≈ 1 (3 runs × 2 LRs × 0.15) | No speech side. Keeps the old recipe, which already shows instability (fine-tuned worse than frozen on C50 / T60). Results could be ready Sun 12-06. |
| **D: C + speech without a sweep, SID and ER only** (skip SC2, the most expensive task) | ≈ 7 | No SC2. That is the task where GRAM-T leads by the most frozen (71.2 vs 31.5–34.5), so it is a weak omission. |

## 6. Reduced scope (Yotam 2026-12-07)

Scope:
- Spatial: ipd16_sac_2x fine-tuned on R8 through the **existing** SAR-SSL path. That is the old recipe: Adam re-created every epoch, constant LR, the better of {1e-3, 1e-4} chosen on val, 20 epochs, batch 8. No new code.
- Speech: **SID-200 and ER only (no SC2)**, for C4, official base_250 and GRAM-T.
- GRAM-T spatial: the existing `gramt_bf` fine-tuned rows, made with the same old recipe.

Costs are fp32 measured rates + 30 %, as in §3.

| block | runs | GPU-h |
|---|---|---|
| ipd16_sac_2x TDOA / T60 / C50, R8, 2 LRs each (the path's own sweep) | 3 jobs | 0.9 |
| (optional) GRAM-T TDOA / T60 / C50 rerun with the current eval code (`gramt_bf` is from 11-16) | 3 jobs | 0.9 |
| SID-200, 30 ep, 4.1-s crops: C4 / official / GRAM-T | 3 | 2.4 + 1.9 + 3.2 = 7.5 |
| ER fold 1, 30 ep: C4 / official / GRAM-T | 3 | 0.5 + 0.4 + 0.7 = 1.6 |
| LR sweep, speech: 3 LRs × 6 ep on SID per model; the chosen LR is reused for ER | 9 | 4.5 |
| **total** | | **≈ 14.5** (≈ 15.4 with the GRAM-T rerun) |

Notes:
- **bf16** would bring this to about 8 GPU-h, after a NaN check.
- **Implementation:** the spatial half needs none. The speech half needs the shared script (SID-200 + ER datasets, local-disk staging, C4 / official / GRAM-T front ends, AdamW + cosine + warm-up, val selection, test on the probe query sets): **about 1 day** including dry runs. Dropping SC2 saves little code.
- **Protocol caveat:** spatial uses the old SAR-SSL recipe and speech uses AdamW + cosine, so the two families are not tuned identically. The old recipe already gave fine-tuned < frozen on ipd16_sac 1× C50 (0.63 vs 0.39) and GRAM-T T60 (0.095 vs 0.070). Read spatial fine-tuned numbers with that in mind.

**Wall clock after go:**
- Spatial: about 1 h including queue, so results the same day.
- Speech: code + dry runs about 1 day; then a sweep phase (about 1 h; the longest job is GRAM-T SID at 6 ep, about 0.65 h) and a full phase (about 3.2 h, set by GRAM-T SID), with 4–6 jobs in parallel and waits under 1 h per phase.
- Go Mon 12-07 morning → spatial Mon 12-07; speech Tue 12-08 evening, Wed 12-09 morning at the latest.

**Cheaper fallback (≈ 6.3 GPU-h):**
- What changes: no speech LR sweep (one LR per model: SSAMBA's 2.5e-4-style for the two Mamba models, a GRAM-style value for GRAM-T), SID 15 ep, ER 30 ep, spatial as above.
- What it gives up: per-model LR tuning, so the comparison can favour whichever model the fixed LR suits; and SID may stop short of convergence.
- **Spatial-only (0.9 GPU-h, no code)** could run today.
