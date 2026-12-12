# RealMAN no-SAC divergence: diagnostic (DIAGNOSTIC ONLY)

Requested by Yotam on 2026-12-12 and pre-registered in decisions.md (09:28). **Nothing here is a SAC comparison.** The SAC run below is only a stable reference.
Code (SAC-SAR-SSL): `code/diag_hooks.py`, the `--diag-log` flag of `code/ssamba_spatial_pretrain.py`, `code/replay_guard.py` and `code/scale_check.py`; `scripts/realman/{diag_divergence.sbatch, param_jump.py, noise_free.py, noise_window.py, diag_summary.py}`.
Outputs: `/scratch200/yotams2/SAC-SAR-SSL/exp/_diag_div/`.

## The event

All three no-SAC RealMAN runs collapsed in the same loss term, MPC (masked patch classification, an InfoNCE loss): nosac_rm near step 6,400, nosac_rm_r2 at step 4,445 and nosac_rm_clip at step 4,534.

The last one, nosac_rm_clip, collapsed despite gradient-norm clipping at C = 5.52. Its MPC loss jumped from 1.15 to 35.2 in one step. The gradient norms just before were normal (about 1, and 2.5 at step 4,531). At step 4,533 the gradient norm was 35.5, clipped to 5.52.

## 1. The spike is in the weights, not in the batch

The guard saved the weights that produced the spike, in `guard_state.pth`. That file holds the state after the update of step 4,533. The batch order can be rebuilt exactly from (seed, epoch); the rebuilt batch equals the one in `GUARD_FIRED.json`.

| Weights | Batches of steps 4,520–4,534: MPC loss (4 mask draws) | Prediction-head output norm, max | MPC logit, max |
|---|---|---|---|
| spike weights (step 4,534) | **26.9–34.0 on every batch** | 306–434 | 1,939–2,888 |
| step-4,400 weights (`latest.pth`) | 1.10–1.22 on every batch | 25.7–26.5 | 484–577 |

With the spike weights, the 14 earlier batches, which trained normally at about 1.15, give the same huge loss. With the step-4,400 weights, the spike batch is ordinary (1.20). The loss is spread across many clips: median per-clip NCE is 6.0, and the top 3 clips hold 14 % of the batch sum. So no single clip was responsible: **one update broke the model for all inputs.**

## 2. Where the update landed: the selective-scan parameters

`param_jump.py` compares `latest.pth` (step 4,400) with `guard_state.pth`. It reports the per-tensor weight change and the ratio of Adam's second-moment estimates (v). A large v ratio marks where a gradient far above that tensor's history landed.

| Run | Largest v ratios, spike vs 4,400 | Tensors |
|---|---|---|
| nosac_rm_clip (clipped) | ×2,393, ×1,833, ×1,048, ×526, ×176 | layer 20 `dt_proj_b` (weight, bias), layer 23 `dt_proj_b`, layer 21 `A_b_log`; then layers 18/20/21 `x_proj_b`, `conv1d_b`, `norm` |
| nosac_rm_r2 (not clipped) | ×10⁵–6.6 × 10⁶ | `x_proj_b`, `dt_proj_b`, `conv1d_b`, `norm`, `in_proj` of layers 7, 10, 11, 13, 15, 19 |

The `_b` suffix marks the backward-direction scan of bidirectional Mamba. `dt_proj` produces the discretisation step Δ, and `x_proj` produces Δ, B and C. The slot-to-name mapping is approximate (by shape order), but it is consistent across tensors.

In both runs the burst hit the same family, the Δ/B/C path of the selective scan, mostly the backward branch. In the clipped run, a single layer took most of it.

**Why clipping didn't help:** clipping scales the whole gradient, but Adam normalises each element by √v. For elements whose history v is small compared with the new gradient, the update is about lr × (1 − β₁)/√(1 − β₂) ≈ 1.6 × lr, whatever the gradient's scale. The spike state shows |m/√v| up to 2.6 in those tensors. A burst clipped to norm 5.5 therefore still moves every affected element by a full step, all in the same direction. This matches the AdamW loss-spike mechanism reported for large models (second-moment underestimation with β₂ = 0.999; Wortsman et al. 2023, *Stable and low-precision training for large-scale vision-language models*).

## 3. The spike is stochastic: an exact resume did not reproduce it

I resumed nosac_rm_clip from `latest.pth` at step 4,400 (full state: weights, optimizer, RNG and guard window; same data order; same config, checked by a config diff), with per-step logging and the guard on. It ran to step 5,000.

I did not resume from `encoder_epoch10.pth`, which holds only weights and no optimizer state, so it would not have followed the same trajectory.

The first 120 steps tracked the original run closely: 20-step mean MPC 1.1618 vs 1.1594 at step 4,420, and 1.1498 vs 1.1518 at step 4,520. They were not bit-identical, because the Mamba scan kernels are nondeterministic. **Step 4,534 was normal (loss 8.68), and no spike occurred in 600 steps.**

So the event depends on tiny trajectory differences, not on the batch or on the step-4,400 state.

## 4. What grows before the spike, and the SAC reference

The table shows 100-step bin means: first bin → last bin of each 600-step resume. Both runs are fp32 with no AMP, had 0 clipped steps, and logged no non-finite value.

| Metric | nosac_rm_clip, steps 4,400 → 5,000 | sac_rm_clip, steps 2,000 → 2,600 (stable reference) |
|---|---|---|
| MPC loss | 1.157 → 1.107 | 1.568 → 1.427 |
| MPC logit std | 188 → 195 (+3 %) | 71 → 82 (+16 %) |
| MPC logit max / min | 518 / −883 → 536 / −909 | 215 / −354 → 245 / −402 |
| positive-logit mean | 66.7 → 69.3 | 39.6 → 43.4 |
| target-patch norm, mean / max | 31.3 / 51.8 (flat; fixed by input normalisation) | 31.3 / 51.6 (flat) |
| prediction norm, mean | 23.9 → 25.0 (+4.5 %) | 13.6 → 14.7 (+8 %) |
| encoder output norm, mean | 28.3 → 28.4 (capped by the final RMSNorm) | 27.8 → 27.9 |
| Mamba layer 0, hidden abs max | 48.6 → 53.7 | 28.1 → 33.4 |
| Mamba layer 12, residual abs max | 198 → 220 | 153 → 167 |
| Mamba layer 23, residual abs max | 931 → 1,048; **bursts 16,604 (step 4,543) and 40,353 (step 4,590)** | 528 → 606; max 905 |
| grad norm, mean (max) | 0.99 → 0.87 (1.65) | 1.14 → 1.21 (1.78) |
| temperature | none (= 1) | none (= 1) |
| AMP | none: fp32, no autocast or GradScaler, MPC matmul forced to fp32; no skipped steps (no scaler exists) | same |

**Steady growth:** the MPC logit scale, the prediction norms and the residual-stream maxima all rise by about 1–3 % per 100 steps in **both** runs. This is slow drift, not a runaway, and it is **not absent in SAC**. In the SAC reference it is even faster relative to its level, but that run sits at an earlier stage (step 2,000 against 4,400), so the two windows are not matched.

The no-SAC run reached step 4,400 with logit std 188 and prediction norm 24. The SAC run, at step 2,000, had 71 and 14. Section 5 compares the arms at matched epochs.

The no-SAC run also showed two transient 16–40× bursts in layer 23's residual with no consequence. The final norm absorbs them, and the gradient did not react. Precursor-like events happen often; they rarely become a spike.

**Burst rate in the original clipped runs (steps 100–2,039, both arms):** median gradient norm 1.33 (no-SAC) and 1.29 (SAC), one step above 5× the median in each. No-SAC's large bursts came later, at steps 2,639 (17) and 2,664 (3,657, clipped and survived), and at 4,533 (the fatal one). The SAC clipped run stopped at step 2,039, so it never covered that range. The unclipped sac_rm ran 11,700 steps without a spike, but it did not log gradient norms.

## 5. Matched-epoch scale (forward only)

Job 24066840 (`code/scale_check.py`, 0.28 GPU-h) loaded each saved encoder snapshot, MPC head included. It used 8 fixed batches of 64 RealMAN pretrain clips with the same masks for every model, train mode and no gradient. Values are batch means, and the layer maxima are mean per-batch maxima. These are weights only: no optimizer state is involved.

| Run @ epoch | MPC loss | logit std | prediction norm (mean) | layer 12 residual max | layer 23 residual max |
|---|---|---|---|---|---|
| sac_rm @2 | 2.77 | 28.2 | 8.3 | 87 | 104 |
| nosac_rm @2 | 2.71 | 29.1 | 9.1 | 83 | 102 |
| nosac_rm_r2 @2 | 2.67 | 30.5 | 9.0 | 88 | 115 |
| sac_rm @5 | 1.67 | 64.7 | 11.4 | 143 | 230 |
| nosac_rm @5 | 1.65 | 65.4 | 12.3 | 134 | 239 |
| nosac_rm_r2 @5 | 1.60 | 67.9 | 12.3 | 160 | 278 |
| sac_rm @10 | 1.23 | **104** | 15.3 | **167** | **400** |
| nosac_rm @10 | 1.23 | **104** | 16.3 | 217 | 456 |
| nosac_rm_r2 @10 | 1.22 | 107 | 16.7 | 274 | **1,230** |
| nosac_rm_clip @10 | 1.18 | 171 | 22.1 | 177 | 868 |
| sac_rm @20 | 0.93 | 164 | 22.7 | 314 | 993 |
| nosac_rm @20 (after its collapse near step 6,400) | 4.50 | 147 | 13.8 | **1.0 × 10⁶** | **3.2 × 10⁷** |
| sac_sim2rm @2 / @5 / @10 / @20 (starts from the sim-pretrained model) | 1.02 / 0.91 / 0.77 / 0.64 | 288 / 299 / 309 / 309 | 30.3 / 32.8 / 34.9 / 35.2 | 217 / 223 / 227 / 209 | 938 / 1,010 / 994 / 798 |

**Reading:**

- **The MPC logit scale does not separate the arms.** At matched epochs, SAC and no-SAC have the same logit std and prediction norms: epochs 2 and 5 are near-identical, and at epoch 10 SAC is at 104 against 104 and 107. The clipped no-SAC run is higher (171), so trajectories that differ only by clipping already diverge by epoch 10.
- **A large logit scale alone does not cause spikes.** sac_sim2rm runs at about 3× sac_rm's scale (std ≈ 300, prediction norm ≈ 35) from epoch 2 onward and never spiked. Logit-scale growth makes a spike *costly* (section 7, amplifier), but it is not the trigger.
- **The difference between the arms is in the Mamba residual stream.** By epoch 10 the no-SAC runs carry larger residual outliers: layer 12 at 217 and 274 against 167; layer 23 at 456 and 1,230 against 400. After its collapse, nosac_rm's residual stream reaches 10⁶–10⁷. This fits the trigger in section 2: gradient bursts through the selective-scan parameters, whose state can amplify outlier tokens. The evidence is weak, though. There are four runs at one epoch, and nosac_rm (456) is close to SAC (400).

## 6. Inputs around the spike

- **Levels:** every clip is rendered to −25 dBFS RMS, with peaks ≤ 0.99. Extreme levels and clipping cannot occur, and none was found: clipped-sample fraction 0 in all 1,920 window clips, near-silent-frame fraction 0.
- **Window vs reference:** I compared the 1,920 clips in batches 4,520–4,534 with 1,024 random training clips. Two to six clips per statistic fall outside the reference's 0.1–99.9 % range: rms, ILD, peak, patch norm. Fifteen do for the log|L| channel maximum. This is roughly chance, because the 0.1/99.9 % points of a 1,024-clip reference are close to its minimum and maximum.
- **Top-loss clips of the spike batch** (45323 BadmintonCourt1, 18333 LivingRoom1, 48142 LivingRoom4, 37389 Classroom1, 43213 LivingRoom4): all have ordinary levels (−23.7 to −24.2 dBFS), ILD −1.7 to −3.0 dB and patch-norm maxima 42–49. Under the step-4,400 weights they score normally.
- **The 12 noise-free clips**, recomputed from the render meta and noise tars: pretrain 872, 1734, 14090, 16503, 18819, 32176, 40834, 43850; preval 562, 1171, 2203, 2830. None is in any of the three spike batches. One passes about every 49 steps. The nearest to the clipped run's spike are steps 4,407 and 4,409, 125 steps earlier, and that window was replayed normally with those weights.
- The three spikes fall at different steps under the same data order (6,400, 4,445, 4,534), and their batches don't overlap (r2's guard batch vs the clipped run's: 0 of 128). This also argues against a data trigger.

## 7. Best explanation

1. **Trigger:** a rare gradient burst concentrated in the selective-scan Δ/B/C parameters of one or a few Mamba layers, mostly the backward scan. Adam with β₂ = 0.999 meets it with an out-of-date second-moment estimate and takes a full-size, coherent step on every affected element. Norm clipping rescales the gradient but barely changes that step, which is why clipping did not prevent the event. The step changes Δ, and so the state decay, in that layer for every input.
2. **Amplifier:** the MPC InfoNCE uses raw dot products between the input patch (norm ≈ 31–52) and the prediction head's output, with no normalisation and no temperature. Healthy logits already have a std of about 190 (no-SAC, step 4,400), so the softmax is saturated, and the loss scales almost linearly with the prediction norm. After the bad step, prediction norms rose from about 26 to 300–430 and MPC went from 1.15 to about 30 on every batch.
3. **Background:** the logit scale and activations drift upward by about 1–3 % per 100 steps in both arms, so the margin before saturation shrinks as training goes on. That may be why all no-SAC events fall after step 4,400 (or 2,600, counting the survived 3,657 burst).
4. **Ruled out:** AMP or overflow (fp32 throughout), data (§6), a single pathological clip (§1), and a deterministic state property (§3).
5. **Why SAC hasn't spiked (open, weak evidence):** not because of a smaller MPC scale; section 5 shows equal logit scales at matched epochs. The only measured difference is larger Mamba residual-stream outliers in no-SAC by epoch 10, which fits more frequent selective-scan gradient bursts. The SAC term may regularise those layers' activations, but no experiment here tests that. The burst rate up to step 2,039 was equal in both arms.

## 8. Proposed fix for BOTH arms (not launched)

I'd change the optimizer, which addresses the trigger and leaves the objectives as they are:

- **AdamW with per-tensor update clipping (StableAdamW):** divide each tensor's update by max(1, RMS(g_t / √v̂_t)), the Adafactor rule, as in Wortsman et al. 2023. This bounds the step exactly when v is out of date, which norm clipping cannot do. A simpler variant is **β₂ = 0.98** (or 0.95), so v tracks bursts faster. Either one replaces gradient-norm clipping.
- **Optional second change (the amplifier):** compute the MPC logits on L2-normalised targets and predictions, with a fixed temperature τ = 0.1 (logits bounded to ±10). This changes the MPC objective itself, so the new pair would not be loss-comparable with the existing sac_rm, sac_2x and sim2rm runs. I would hold it unless the optimizer fix alone fails.
- **Not recommended:** bf16, since training is already fp32 and lower precision would only add risk; a lower global LR, which changes both arms' recipes more broadly than needed.
- **Test before any full pair (needs Yotam's go):** about 1,000 steps of each arm from step 0 with the fix, checking that training, val loss and probe-relevant behaviour track the existing runs. A full rerun of both arms with the same seed follows, then the pre-registered rule, re-registered for the new pair. Section 3 shows a single run's spike is stochastic, so a clean rerun is evidence, not proof. The rule should stay "guard fires → stop".

## Compute

| Job | GPU-h |
|---|---|
| nosac resume + replay (24065491) | 1.47 |
| sac resume (24065492) | 1.68 |
| ep10 embed (24065441) | 0.25 |
| scale check (24066840) | 0.28 |
| **Total** | **3.68** |

Yotam's estimate was about 1 GPU-h. The overrun comes from per-step logging (Python loops over clips), the guard-batch replay, and the SAC arm's 7.4 s/step. CPU jobs: noise_free, param_jump ×2, noise_window.
