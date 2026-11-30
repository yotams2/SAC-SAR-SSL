# EXP-20261130-interaural
State: running
RQ: RQ1 (now including "spatial-only": is the unprivileged spatial encoder free of speech content?)

## Technical (Claude)
- What: an interaural-only spatial encoder, so that stage 2 has a truly spatial partner. ipd16_sac carries speech
  (SC2 19.4, above Pilot A's spectral 14.8) and the suspected path is its log|L| channel. Two arms, 30 ep each:
  - A1 `ipd3_sac`: input = ILD + cos IPD + sin IPD (ipd16 without log|L|) + SAC λ 0.02.
  - A2 `ipd3_nosac`: the same without SAC.
- IPD weighting (checked in code, ssamba_spatial.stft_frontend): ipd16's cos / sin IPD are cos / sin of
  angle(L R*), i.e. unit-magnitude and NOT weighted by magnitude. So no change is needed: ipd3 = channels 1..3 of
  ipd16 exactly (_interaural_check.py asserts it, and cos² + sin² = 1 per bin). ILD = log(|R| + 1e-3) − log(|L| + 1e-3)
  (level-free ratio; in near-silent bins it is noise-dominated).
- Parent runs: ipd16_sac (A1's parent), ipd16_nosac (A2's counterpart); card EXP-20261130-stage1profile.
- Changes vs parent (args.json diff, launcher scripts/launch_interaural.sh):
  - A1 vs ipd16_sac: `input` ipd → ipd3 (a new argument; absent from ipd16_sac's args.json = its default 'ipd') and
    nothing else. Consequences inside the model: patch embedding and MPG / MPC heads 3 × 16 × 16 instead of 4 × 16 × 16
    (MPG / MPC reconstruct the same 3 channels), 3 channel statistics.
  - A2 vs A1: `sac_lambda` 0.02 → 0.
  - Everything else = ipd16_sac: SSAMBA base 24 layers, 16 × 16 patches on the hop-256 SAR-SSL STFT (256 × 256 →
    256 tokens), MPG 10 + MPC 1 (150 of 256 patches, cluster masking), SAC CWCL on the same 5 signal-derived cues
    (coherence low / mid / high, GCC-PHAT max, TDOA; computed from the clip's STFT, not from the input channels),
    σ 0.613, τ 0.15, AdamW 4e-4, bs 128, plateau LR, 30 epochs, seed 1, unpaired-4s v1 (`simu_pretrain.tar`,
    re-staged on scratch 11-30, index rebuilt: pretrain 50,000 / preval 4,000 / pretest 4,000).
- How ipd16_sac's config was verified: its training arguments are not reconstructed. The trainer writes args.json
  at launch (exp/ssamba_pretrain/ipd16_sac/args.json, 11-14), and the job log of 11-13 records the command
  (`ipd16_sac --sac-lambda 0.02`). What was never recorded is the DATA generation command (RunAI). The trainer
  code was committed on 11-16 (7cfc455), after the run, so the dry run replays ipd16_sac's args.json with today's code
  for 20 steps and compares the step-20 losses with its own log.jsonl.
- Baseline rows (all 30 ep, unpaired-4s v1 unless noted; frozen):
  | row | TDOA | T60 | DRR | C50 | ABS | SC2 | SID | ER |
  |---|---|---|---|---|---|---|---|---|
  | ipd16_sac | 1.311 | 0.0474 | 1.569 | 0.390 | 0.0512 | 19.4 | 13.0 | 51.3 |
  | ipd16_nosac | 2.430 | 0.0514 | 1.563 | 0.422 | 0.0494 | 19.1* | 15.7* | 49.5* |
  | random-init ipd16 | – | – | – | – | – | 3.1 | 9.1 | 46.8 |
  | random-init interaural-only | – | – | – | – | – | measured here (A1's eval) | | |
  | SwapSAC 30 ep s1 / s2 (paired v2, privileged; reference) | 1.335 / 1.381 | 0.0918 / 0.0863 | 1.416 / 1.392 | 0.534 / 0.597 | 0.0762 / 0.0730 | – | – | – |
  \* 11-17 probe (pre-fp32-fix); ipd16_sac's identical rerun on 11-30 suggests the fix does not move these encoders.
- Evals (frozen, current code, nice 100; scripts/evals/interaural*.sh via pretrain_gate): TDOA T60 DRR (one job) +
  C50 ABS (one job), lineareval R8 20 ep lr 1e-3 / 1e-4, `--ssamba-input ipd3`; SC2 / SID / ER with ipd16_sac's
  readout (4.112-s windows; SC2 mean over patches; SID / ER 16 row means concatenated); + random-init interaural-only.
- Cost: training 2 × ~11.7k steps (estimate from the dry run below); evals 4 spatial jobs × 5–10 h + 2 probe jobs × ~15 min.
- Pass rule (pre-registered; also in RUNS.md Decisions), A1 is "confidently spatial" if, vs ipd16_sac:
  1. speech near the random-init interaural-only floor: SC2 within ~3 points and SID within ~2 points of it;
  2. TDOA within ±0.3 of ipd16_sac's 1.311 (10-ep seed spread);
  3. T60, DRR, C50, ABS each no more than ~20 % worse than ipd16_sac (T60 ≤ 0.0569, DRR ≤ 1.883, C50 ≤ 0.468,
     ABS ≤ 0.0614).
  If T60 fails, it is reported separately: the planned follow-up is a level-free decay feature (interaural coherence
  or a normalised envelope), not log|L|. A2 is reported with the same clauses (vs ipd16_nosac for the spatial ones).
- Dry run 23856441 (A100-80GB compute-0-285, 11-30 19:24–19:52; PASS):
  - checks: ipd frontend = independent formula (max diff 0); ipd3 = ipd[:, 1:] exactly; cos² + sin² − 1 ≤ 2.4e-7
    (unweighted IPD); ipd16_sac loads strictly, wrapper vs manual pooled embedding identical; ipd3 model patch
    embedding (768, 3, 16, 16), MPG / MPC targets 3 × 256.
  - replay of ipd16_sac's args.json with today's code, step-20 means vs its own log: mpg 0.98598 / 0.98601, mpc
    5.2344 / 5.2351, sac 4.84998 / 4.84993, loss 15.1912 / 15.1922, acc 0.0170 / 0.0169 → ≤ 0.01 % (tolerance 2 %).
  - args.json diffs: replay vs ipd16_sac {input: absent → ipd (= its default)}; A1 vs ipd16_sac {input: → ipd3};
    A2 vs A1 {sac_lambda: 0.02 → 0}. Channel statistics of ipd3 = ipd16's channels 1..3.
  - speed on the A100: A1 8.1 s/step, A2 5.3 s/step (steps 21–40).
- Jobs: launched 11-30 19:55 (scripts/launch_interaural.sh, exclude compute-0-[18,53,58,291,300,376,419,420]): A1 ipd3_sac piece 23858682 + eval gate 23858683 (-> evals/interaural_sac.sh); A2 ipd3_nosac piece 23858684 + eval gate 23858685 (-> evals/interaural_nosac.sh).

## Yotam's answers (before launch)
- Q1 (which RQ, one sentence): RQ1.
- Q2 (expectation, why): expect less spectral leakage: SC2 down by at least 5 points and SID near the random-init level.
- Q3 (what result changes the next step, to what): if speech accuracy doesn't drop, the leakage isn't (only) from log|L|.

(Research-journal process discontinued 11-30 evening (Yotam): this is the last card; kept as a record, no conclusion step.)

## Result (Claude)

## Conclusion (Yotam)
