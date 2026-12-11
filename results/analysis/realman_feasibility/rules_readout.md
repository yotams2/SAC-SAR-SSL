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

## Epoch-10 snapshots, SAC vs no-SAC (EXPLORATORY, 2026-12-12 01:10; no rule; Yotam's night plan item 2)

Epoch 10 = step 3,900, before both no-SAC divergences (nosac_rm step 6,400; nosac_rm_r2 step 4,445), so both no-SAC snapshots are pre-collapse. Same probe protocol (ridge, val-chosen alpha, 7 test scenes / 1,528 clips, scene bootstrap 4,000 draws). Jobs 24060095–98; embeddings `exp/realman_probe_ep10`.

| Model @ ep10 | TDOA µs (boot 95 %) | Distance m | DRR dB |
|---|---|---|---|
| ipd16_sac_rm | **40.5** (34.5–46.6) | 0.552 | 1.97 |
| ipd16_nosac_rm (original) | 56.2 (49.9–62.0) | **0.535** | **1.74** |
| ipd16_nosac_rm_r2 | 58.2 (48.9–69.9) | 0.562 | 1.80 |

| Ratio sac / nosac | vs r2: ratio (boot 95 %, LOSO) | vs original |
|---|---|---|
| TDOA | **0.696** (0.59–0.79; LOSO 0.66–0.73, all ≤ 0.95) | **0.721** (0.59–0.85; LOSO 0.68–0.77) |
| Distance | 0.982 (0.94–1.05) | 1.031 (0.96–1.17) |
| DRR | 1.091 (0.90–1.57) | 1.129 (0.99–1.33) |

**Reading (exploratory):** at matched epoch-10 checkpoints SAC gives a ≈ 30 % lower TDOA error on real data, robust to every scene drop and every bootstrap draw. Distance shows no difference, and DRR leans towards no-SAC (CIs include 1). For reference, final sac_rm is 38.6 µs (ep10 40.5). This is not the pre-registered test; the clipped pair is (SAC HELPS ON REAL, clipped).
