# RealMAN pilot: readout of the pre-registered rules (2026-12-12 00:35)

Rules: decisions 2026-12-09 08:08. Test TDOA MAE, pair 9–13, 7 held-out scenes (1,528 clips), frozen ridge probe, single seed.
Uncertainty, added at Yotam's request (12-12):
- **Scene bootstrap:** resample the 7 test scenes with replacement, clip-weighted MAE, 4,000 draws.
- **Leave-one-scene-out (LOSO):** drop each test scene in turn; the probe is not refit.

Neither is part of the pre-registered rules. Code: SAC-SAR-SSL `scripts/realman/probe_ci.py` (job 24059757); the per-clip errors reproduce `probe_results.json` exactly.

## Verdicts

| Rule | ratio | threshold | verdict | bootstrap 95 % CI | draws passing | LOSO range |
|---|---|---|---|---|---|---|
| REAL DATA HELPS: min(sac_rm, sac_sim2rm) / sac_2x | 0.889 | ≤ 0.95 | **PASS** | 0.746 – 1.087 | 73% | 0.843 – 0.959 (worst without BasketballCourt1) |
| REAL-ONLY SUFFICES: sac_rm / sac_sim2rm | 1.250 | ≤ 1.05 | **FAIL** | 0.994 – 1.481 | 6% | 1.151 – 1.339 (worst without Library) |
| SAC HELPS ON REAL: sac_rm / nosac_rm_r2 | — | ≤ 0.95 | **not computable** | — | — | — |

- **REAL DATA HELPS passes by the letter, but it is fragile.** sac_sim2rm (30.9 µs) is the minimum. The bootstrap interval reaches 1.09, and the rule passes in only 73 % of draws. Without BasketballCourt1 the ratio is 0.959, just above the threshold.
- **REAL-ONLY SUFFICES fails, robustly.** sac_rm is 25 % worse than sac_sim2rm; the rule passes in 6 % of draws and in no LOSO subset. Real data alone does not replace sim pretraining here.
- **SAC HELPS ON REAL: no valid no-SAC run.** nosac_rm collapsed at step ~6,400. Its rerun was stopped by the loss guard at step 4,445 (patch-contrastive term 89.6, against a mean of 8.8). No run with SAC has shown a spike.

## TDOA, all models (µs)

| Model | test MAE | scene-bootstrap 95 % CI | LOSO range |
|---|---|---|---|
| PinnaNet | 30.4 | 24.0 – 36.6 | 28.3 – 32.0 |
| **ipd16_sac_sim2rm** | 30.9 | 27.2 – 36.0 | 29.2 – 32.1 |
| ipd16_sac_2x | 34.8 | 28.5 – 41.7 | 31.7 – 37.3 |
| **ipd16_sac_rm** | 38.6 | 33.9 – 45.8 | 35.0 – 39.7 |
| CCSR+SAC | 42.0 | 33.5 – 52.1 | 37.1 – 44.7 |
| ipd16_nosac_2x | 61.5 | 49.9 – 74.5 | 56.8 – 65.8 |
| CCSR | 61.8 | 51.7 – 74.1 | 55.7 – 64.4 |
| GRAM-T | 115.5 | 101.9 – 127.0 | 112.9 – 121.3 |
| ipd16_nosac_rm (collapsed; context) | 152.8 | 134.3 – 173.0 | 145.4 – 158.3 |
| untrained ipd16 | 165.6 | 142.2 – 190.4 | 155.6 – 172.3 |
| predict the train mean | 215.4 | 194.1 – 242.7 | 205.1 – 222.6 |

- **Overlapping intervals:** PinnaNet, sac_sim2rm and sac_2x overlap widely. With 7 scenes, the intervals are wide for every model.
- **sac_rm has the worst val/test gap:** val 44.3 µs against test 38.6 µs; the other models have val below or near test.

## Distance (report-only; m)

| Model | test MAE | scene-bootstrap 95 % CI | LOSO range |
|---|---|---|---|
| ipd16_sac_2x | 0.503 | 0.342 – 0.690 | 0.436 – 0.555 |
| **ipd16_sac_rm** | 0.504 | 0.327 – 0.705 | 0.439 – 0.555 |
| **ipd16_sac_sim2rm** | 0.524 | 0.358 – 0.710 | 0.453 – 0.559 |
| PinnaNet | 0.558 | 0.390 – 0.712 | 0.501 – 0.608 |
| ipd16_nosac_2x | 0.558 | 0.393 – 0.779 | 0.467 – 0.610 |
| GRAM-T | 0.635 | 0.409 – 0.824 | 0.569 – 0.701 |
| ipd16_nosac_rm (collapsed; context) | 0.716 | 0.560 – 0.904 | 0.635 – 0.754 |
| CCSR+SAC | 0.727 | 0.583 – 0.850 | 0.674 – 0.762 |
| predict the train mean | 0.835 | 0.634 – 1.099 | 0.703 – 0.880 |
| CCSR | 0.859 | 0.549 – 1.181 | 0.705 – 0.939 |
| untrained ipd16 | 0.890 | 0.683 – 1.116 | 0.796 – 0.940 |

RealMAN pretraining does not change distance: sac_rm 0.504 and sac_sim2rm 0.524, against sac_2x 0.503.

## Epoch-10 snapshots, SAC vs no-SAC (EXPLORATORY; no rule; updated 2026-12-12 09:40 with a third no-SAC point)

Epoch 10 = step 3,900, before every no-SAC divergence (nosac_rm 6,400; nosac_rm_r2 4,445; nosac_rm_clip 4,534), so all three no-SAC snapshots are pre-collapse. The three no-SAC runs share config and seed; nosac_rm_clip differs only by gradient clipping at C = 5.52. Before epoch 10 that clipping acted on 7 steps: 0–3, 216, 2,639, and 2,664, where the gradient norm was 3,657. Same probe protocol (ridge, val-chosen alpha, 7 test scenes / 1,528 clips, scene bootstrap 4,000 draws). Jobs 24060095–98 and 24065441–42 (nosac_rm_clip); embeddings `exp/realman_probe_ep10`.

| Model @ ep10 | TDOA µs (boot 95 %; LOSO) | Distance m (boot 95 %) | DRR dB (boot 95 %) |
|---|---|---|---|
| ipd16_sac_rm | **40.5** (34.5–46.6; 37.9–41.8) | 0.552 (0.39–0.73) | 1.97 (1.47–2.63) |
| ipd16_nosac_rm_clip | 47.5 (42.0–53.5; 44.8–48.7) | **0.504** (0.37–0.64) | 1.82 (1.42–2.30) |
| ipd16_nosac_rm (original) | 56.2 (49.9–62.0; 54.7–58.9) | 0.535 (0.34–0.75) | **1.74** (1.29–2.39) |
| ipd16_nosac_rm_r2 | 58.2 (48.9–69.9; 53.9–61.6) | 0.562 (0.38–0.76) | 1.80 (1.11–2.81) |

Ratio sac_rm@ep10 / nosac@ep10 (boot 95 %; LOSO range; share of draws ≤ 0.95):

| Target | vs nosac_rm_clip | vs nosac_rm_r2 | vs nosac_rm |
|---|---|---|---|
| TDOA | **0.852** (0.755–0.955; 0.817–0.885; 97 %) | **0.696** (0.586–0.786; 0.664–0.734; 100 %) | **0.721** (0.587–0.852; 0.677–0.766; 100 %) |
| Distance | 1.094 (1.020–1.160; 1.063–1.113; 0 %) | 0.982 (0.937–1.052; 0.962–1.005; 9 %) | 1.031 (0.956–1.169; 1.008–1.066; 1 %) |
| DRR | 1.078 (0.930–1.234; 1.034–1.129; 5 %) | 1.091 (0.901–1.573; 1.011–1.282; 11 %) | 1.129 (0.990–1.329; 1.071–1.187; 1 %) |

**Reading (exploratory):** SAC's epoch-10 TDOA advantage holds against all three no-SAC points, but against the clipped run it is 15 %, not 30 %. Every LOSO drop still passes, but the bootstrap upper bound (0.955) touches the threshold. The three no-SAC runs share config and seed, yet span 47.5–58.2 µs at epoch 10. That is about 11 µs, comparable to the SAC gap itself. This spread comes from nondeterminism plus clipping, and it means one no-SAC run is not a stable reference. On distance, SAC is *worse* than the clipped no-SAC run (ratio 1.09; CI excludes 1). On DRR, SAC leans worse against all three (all CIs include 1). Final sac_rm is 38.6 µs (ep10 40.5). None of this is the pre-registered SAC HELPS ON REAL test.

## Seen-room advantage (REPORT-ONLY, 2026-12-12, Yotam)

**Question:** how much easier is the TDOA probe when the test rooms were seen in the probe's training set, as in RealMAN's official split, where scenes are shared and speakers disjoint?

**No new embeddings were computed (CPU only).** The probe's **val** split is exactly that setting: official VAL utterances of the training scenes, with 0 speakers shared with train. Only **9 of its 12 scenes** have training clips (591 clips). BasketballCourt2, Cafeteria3 and OfficeRoom1 (551 clips) are val-only, so they are unseen rooms too, and serve as a within-val control.

**Protocol change for this check:** alpha is chosen by 5-fold speaker-grouped CV on train, so val is not used for selection. Because of that, the test7 numbers differ slightly from the rules table (sac_2x 36.6 here vs 34.8). Code: `scripts/realman/seen_room.py`, job 24067104; `exp/realman_probe/seen_room.json`.

| Model | seen rooms (9 shared scenes, 591 clips) | val-only rooms (3 scenes, 551) | test7, held-out rooms (1,528) | test7 / seen | full val (12 scenes): MAE (boot 95 %) | test7 / full val (boot 95 %) |
|---|---|---|---|---|---|---|
| **ipd16_sac_2x** | 32.8 | 33.9 | 36.6 | **×1.12** | 33.3 (30.1–37.8) | 1.10 (0.87–1.35) |
| **ipd16_nosac_2x** | 49.4 | 63.3 | 60.9 | **×1.23** | 56.1 (48.7–64.0) | 1.08 (0.84–1.39) |
| **PinnaNet** | 26.3 | 32.6 | 32.9 | **×1.25** | 29.3 (24.5–33.6) | 1.12 (0.86–1.45) |
| ipd16_sac_sim2rm (context) | 27.3 | 28.4 | 30.9 | ×1.13 | 27.8 (23.3–31.9) | 1.11 (0.92–1.39) |
| ipd16_sac_rm (context) | 40.5 | 50.0 | 43.6 | ×1.08 | 45.1 (34.6–56.1) | 0.97 (0.71–1.36) |
| GRAM-T (context) | 102.4 | 111.5 | 118.9 | ×1.16 | 106.8 (98.2–114.7) | 1.11 (0.97–1.26) |
| *predict the train mean* | — | — | 215.4 | — | 197.4 | — |

**Reading:**

- **The seen-room advantage is modest: test7 error is 12–25 % above seen-room error** for the three requested models. With the full val as "seen", no gap is distinguishable from zero (CIs 0.84–1.45). The 9-scene numbers have no CI, because per-clip errors were not kept; computing them is a rerun of the CPU job.
- **The gap looks like a real room effect for nosac_2x and PinnaNet but not for sac_2x.** For nosac_2x and PinnaNet, the unseen val-only rooms land near test7 (63.3 vs 60.9; 32.6 vs 32.9). sac_2x is nearly flat across seen, val-only and test7 (32.8 / 33.9 / 36.6).
- **Caveat on scene mix:** the scene sets differ in TDOA spread (mean |TDOA| 197 µs in val vs 216 in test7), so part of any gap is scene mix. Measured against the predict-the-mean baseline, the ratios are almost equal in seen and unseen (sac_2x 0.169 / 0.170; PinnaNet 0.149 / 0.153).
- **Implication:** our held-out-scene numbers are a moderately harder setting than the official split. Published shared-scene results would look about 10–25 % better on this probe. That is context only; no rule uses it.

