# Unprivileged two-stage pilot (sprint "Unprivileged joint encoders", 30 Nov – 13 Dec 2026)

Brief (Yotam, 30 Nov): a "from the wild" setup with no paired data, no RIRs and no dry speech anywhere.
Stage 1 = a spatial encoder trained on unpaired reverberant noisy binaural speech (ipd16, MPG + MPC + SAC with
signal cues). Stage 2 = a spectral encoder trained next to it with the spatial encoder FROZEN, so the spectral
encoder is pushed to encode what the spatial one doesn't. Cards: `results/journal/cards/EXP-20261130-stage1profile.md`,
`EXP-20261130-stage2.md`.

All numbers are frozen (linear) probes, one seed unless noted. Spatial tasks: test MAE (lower is better), R8
lineareval, 800 clips, 20 epochs, lr 1e-3 / 1e-4 by validation (the protocol of every spatial row since 11-14).
Speech: SC2 / SID linear accuracy %, ER linear UA % (binaural IEMOCAP fold 1), pretrain_probe readout a (SC2 mean
over tokens; SID / ER frequency-row means concatenated).

## Stage 1: the unprivileged spatial encoder (`ipd16_sac`)

**What it is.** `/scratch200/yotams2/SAC-SAR-SSL/exp/ssamba_pretrain/ipd16_sac/encoder_final.pth`, the "ipd16
pretrained + SAC" model of the 16 Nov report (code/ssamba_spatial_pretrain.py, job 23624669).
- Data: unpaired-4s v1 = `simu_pretrain.tar`: the SAR-SSL simulated pretraining set (gen_simu.py; WSJ0 tr / dt / et
  for pretrain / preval / pretest). 50,000 training clips, validation = preval (4,000), 4.112 s at 16 kHz,
  2 omni mics. Priors = gen_simu.py defaults (room 3–15 × 3–10 × 2.5–6 m, T60 0.2–1.3 s, diffuse white noise,
  SNR 15–30 dB, array 10 cm × 0.3–2); the RunAI generation command was not recorded.
- Objective: 10 × MPG + 1 × MPC (150 of 256 patches, cluster masking) + 0.02 × in-batch SAC (CWCL) on 5 signal cues
  of the input (coherence low / mid / high, GCC-PHAT max, TDOA; σ 0.613, τ 0.15). AdamW 4e-4, bs 128, plateau LR,
  30 epochs.

**Are its numbers current?** Yes. All five frozen probes ran through `--upstream ssamba_spatial` with the same
protocol as the 11-28 coverage table (identical model description strings in the result files). Since then the only
change on that path is how per-epoch downstream checkpoints are stored (SAC-SAR-SSL 7402a06, 11-27), verified
bit-identical (light_ckpt_check, job 23806491). Its speech probe (11-17) is older than the fp32 probe fix and is being
rerun (card EXP-20261130-stage1profile).

| task (frozen MAE) | ipd16_sac, unprivileged, 30 ep | SwapSAC 30 ep, s1 / s2 (mean) | C 30 ep (swap, no teacher) | ipd16_nosac, 30 ep | vs SwapSAC mean |
|---|---|---|---|---|---|
| TDOA | **1.311** | 1.335 / 1.381 (1.358) | 2.465 | 2.430 | −3.5 % |
| T60 | **0.0474** | 0.0918 / 0.0863 (0.0890) | 0.0700 | 0.0514 | −47 % |
| DRR | 1.569 | 1.416 / 1.392 (1.404) | **1.269** | 1.563 | +11.8 % |
| C50 | 0.390 | 0.534 / 0.597 (0.565) | **0.387** | 0.422 | −31 % |
| ABS | 0.0512 | 0.0762 / 0.0730 (0.0746) | 0.0746 | **0.0494** | −31 % |

Jobs: ipd16_sac 23635572 (TDOA, T60), 23652531 (DRR, C50, ABS); ipd16_nosac 23635571, 23652530; SwapSAC 23815726 /
23815316, 23816251 / 23816255; C 30 ep 23774072, 23816227.

Speech probes of the stage-1 encoder (leakage of speech into the spatial encoder), rerun 11-30 with the current
probe code (job 23853619; readout a: 4.112-s windows, SC2 mean over all real patches, SID / ER 16 row means
concatenated): SC2 19.4 / SID 13.0 / ER 51.3, identical to the 11-17 run. Random-init ipd16: 3.1 / 9.1 / 46.8.
Pilot A spectral (same data, 10 ep): 14.8 / 34.0 / 54.3.

Facts, not interpretation:
- The unprivileged encoder matches SwapSAC on TDOA (within 5 %) and beats it on T60, C50 and ABS; it is 12 % worse
  on DRR. C 30 ep is the best on DRR and C50.
- Most of the room-task advantage is there without SAC too (ipd16_nosac T60 0.051, C50 0.42, ABS 0.049). SAC's clear
  effect is on TDOA (1.31 vs 2.43).
- Different pretraining sets: unpaired-4s v1 (WSJ0, 50k clips) vs paired v2 (48k clips, scene × utterance design).
  The downstream sets come from the same SAR-SSL simulator family as both.

## Stage 2: spectral encoder next to the frozen stage-1 encoder

Launched 11-30 17:05 (S2a 23854974; S2b via the weight gate 23856123). Design, dry run, pass rule and baselines:
card EXP-20261130-stage2. Results here when the evals land.
