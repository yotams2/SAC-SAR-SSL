# EXP-20261130-stage1profile
State: concluded
RQ: RQ1

## Technical (Claude)
- What: complete the frozen profile of the unprivileged spatial encoder (stage 1 of the two-stage pilot) and put it
  next to the privileged SwapSAC 30 ep and the no-teacher swap (C 30 ep).
- Parent run: `ipd16_sac` = `/scratch200/yotams2/SAC-SAR-SSL/exp/ssamba_pretrain/ipd16_sac/encoder_final.pth`
  (code/ssamba_spatial_pretrain.py, job 23624669, 11-13 → 11-14). This is the "ipd16 pretrained + SAC" model of the
  16 Nov report (log 2026-11.md, 11-16 10:05).
  - Data: unpaired-4s v1 = `simu_pretrain.tar` = the SAR-SSL simulated pretraining set (gen_simu.py, stage pretrain,
    WSJ0 sources, tr for pretrain / dt for preval): 50,000 training clips (`pretrain` split), validation = `preval`
    (4,000 clips; `pretest` 4,000 untouched), 4.112 s, 16 kHz, 2 omni mics 10 cm × scale 0.3–2. Priors = gen_simu.py's
    defaults (the RunAI generation command was not recorded; the drawn values are in the per-clip _info.npz on
    /moshe-data): room 3–15 × 3–10 × 2.5–6 m, T60 0.2–1.3 s, diffuse white noise, SNR 15–30 dB.
    No pairs, no RIRs, no dry speech used by the method.
  - Objective: 10 × MPG + 1 × MPC (mask 150 of 256 patches, cluster masking) + 0.02 × in-batch SAC (CWCL; the 5
    SAR-SSL spatial features from the input signal: coherence low / mid / high, GCC-PHAT max, TDOA; σ 0.613, τ 0.15).
    AdamW 4e-4, bs 128, ReduceLROnPlateau, 30 epochs (11.7k steps), seed 1. Input ipd16.
- Changes vs parent: none (evaluation only).
- What already exists (checked 11-30): all five frozen spatial probes, same protocol as the 11-28 coverage table
  (lineareval, R8, 800 training clips, 20 ep, lr 1e-3 / 1e-4 by val, MLP head, test MAE), through the same code path
  (`--upstream ssamba_spatial`; the description strings of the result files are identical). Since then the
  ssamba_spatial eval path changed only in how per-epoch checkpoints are stored (7402a06, 11-27), which was verified
  bit-identical (light_ckpt_check, job 23806491). So the old numbers are current-code numbers:
  TDOA 1.311 (job 23635572), T60 0.0474 (23635572), DRR 1.569 (23652531), C50 0.390 (23652531), ABS 0.0512 (23652531).
- What is stale: the speech probes (SC2 19.4 / SID 13.0 / ER 51.3, `ipd16_probe_2026-11-17`) were written 11-17
  00:48, before the fp32 probe fix (b79106d, 11-17 08:29). Readout: ipd16 path, 4.112-s windows; SC2 = mean over all
  real patches; SID / ER = the 16 frequency-row means concatenated (16 × 768).
- Jobs proposed:
  (a) speech probe rerun, current code: `ipd16_probe.sbatch` with `--tasks sc2,sid,iemocap`, models ipd16_sac + random
      init (label `ipd16sac_probe_2026-11-30`), nice 100. ~10 GPU-min.
  (b) OPTIONAL reproducibility rerun of the spatial tasks with today's code (EVAL_TASKS="TDOA T60 DRR C50 ABS",
      lineareval, label `pre_sac_final_r1130`), nice 100. 2 jobs, 5–8 h each. Not needed for the numbers (see above).
- Baseline rows: SwapSAC 30 ep (V1b A′ λ0.1, anchors off; seeds 1 / 2), C 30 ep (no teacher). Both paired v2, privileged.
- Cost: (a) ~10 GPU-min; (b) ~10–16 GPU-h at nice 100. Expected: (a) within the hour of launch; (b) overnight.
- Pass rule (pre-registered; RQ1 is a measurement): per task, "matches" = within 5 % of the SwapSAC two-seed mean
  (the Phase 1 band), "better" / "worse" beyond. Speech probes: reported, with the readout.
- Jobs: speech probe rerun 23853619 (ipd16_probe.sbatch, sc2,sid,iemocap, ipd16_sac + random, nice 100) -> _probes/ipd16sac_probe_2026-11-30.jsonl

## Result so far (existing numbers, frozen test MAE, lower is better)

| task | ipd16_sac (unprivileged, 30 ep) | SwapSAC 30 ep s1 / s2 (mean) | C 30 ep | vs SwapSAC mean |
|---|---|---|---|---|
| TDOA | 1.311 | 1.335 / 1.381 (1.358) | 2.465 | −3.5 % (matches) |
| T60 | 0.0474 | 0.0918 / 0.0863 (0.0890) | 0.0700 | −47 % (better) |
| DRR | 1.569 | 1.416 / 1.392 (1.404) | 1.269 | +11.8 % (worse) |
| C50 | 0.390 | 0.534 / 0.597 (0.565) | 0.387 | −31 % (better) |
| ABS | 0.0512 | 0.0762 / 0.0730 (0.0746) | 0.0746 | −31 % (better) |

Caveats: one seed of ipd16_sac; different pretraining sets (unpaired-4s v1, WSJ0, 50k clips vs paired v2, 48k clips);
the no-SAC arm (`ipd16_nosac`, same data) already has T60 0.051 / C50 0.42 / ABS 0.049, so most of the room-task
advantage is not from SAC; SAC's clear effect is TDOA (1.31 vs 2.43).

## Yotam's answers (before launch)
- Q1 (which RQ, one sentence): RQ1 sor tof - it looks for spectral leakage
- Q2 (expectation, why): I expect to see low performance on the spectral tasks when using the spatial encoder
- Q3 (what result changes the next step, to what): If i see a performance comparable to pilot A's spectral encoder, ill change the setup to get the encoder more concentrated on spatial info
- Scope (Yotam 11-30): skip the spatial reproducibility rerun; only job (a), the speech probe rerun.

## Result (Claude)
Speech probe rerun 23853619 (11-30 16:50–17:15, current code, fp32; _probes/ipd16sac_probe_2026-11-30.jsonl).
Readout a: 4.112-s windows; SC2 mean over all real patches; SID / ER 16 row means concatenated. Linear probes.

| encoder | SC2 acc % | SID acc % | ER UA % |
|---|---|---|---|
| ipd16_sac (spatial, stage 1), 11-30 rerun | 19.4 | 13.0 | 51.3 |
| ipd16_sac, 11-17 (pre-fp32-fix) | 19.4 | 13.0 | 51.3 |
| random-init ipd16 SSAMBA | 3.1 | 9.1 | 46.8 |
| Pilot A spectral (Q3's reference), unpaired-4s v1, 10 ep | 14.8 | 34.0 | 54.3 |
| chance | 2.9 | 0.5 | 25.0 |

Verdict vs Q3's reference: SC2 above Pilot A spectral (+4.6), SID far below (−21.0), ER below (−3.0). The rerun
reproduces the 11-17 numbers to the printed digit (the fp32 fix did not change this encoder's numbers). Single seed.
Spatial tasks unchanged (table above; no rerun, Yotam 11-30).

## Conclusion (Yotam)
- The so-called spatial encoder has spectral information leaking into it (SC2 19.4, above Pilot A's spectral encoder), so it isn't spatial-only. HSIC against it would penalise the spectral encoder for doing its job, so stage 2 was stopped.

(Research-journal process discontinued 11-30 evening (Yotam); this card is kept as a record.)
