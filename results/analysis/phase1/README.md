# Phase 1 (Yotam 11-28): P2 / P3 pilots

## P2 amendment: which clip-resolution target? (CPU check, no training)

Code: SAC-SAR-SSL code/data_generation/d2b_coherence.py (job 23821470, 10 min).

**Protocol** (D2's):
- every clip is re-rendered with two independent noise draws;
- 500 scene groups (held-out scenes × 4 utterances) and 500 utterance groups (× 4 scenes);
- variance is split into room main / speech main / interaction / noise, per component and per band (the P2 head's 16 bands of 16 bins).

**IC terciles:** each (group, band) cell is assigned by its group-mean IC (cut points 0.329 / 0.432). Shares are then recomputed within the tercile. IC itself is range-restricted inside a tercile, so its tercile shares are low by construction.

**Variants:**
- **V4** (the P2 code before the amendment): cos / sin of the per-bin clip cross-spectrum angle and per-bin IC, each averaged over the band; plus the band clip ILD.
- **V2:** Re / Im of γ_b = C_b / √(P_L,b P_R,b), where C_b, P_L,b and P_R,b are means over t and over f in b.
- **V3:** V2 + clip ILD.
- **V2pb** (extra row, not in the rule): Re / Im of the per-bin γ_f, averaged over the band.

| variant / component | room (all) | noise | interaction | room, low IC | mid IC | high IC |
|---|---|---|---|---|---|---|
| V4 cos IPD | 0.939 | 0.004 | 0.056 | 0.869 | 0.962 | 0.977 |
| V4 sin IPD | 0.947 | 0.005 | 0.051 | 0.887 | 0.954 | 0.982 |
| V4 IC | 0.816 | 0.001 | 0.106 | 0.263 | 0.318 | 0.615 |
| V4 / V3 ILD | 0.876 | 0.027 | 0.096 | 0.890 | 0.889 | 0.840 |
| V2 Re γ | 0.934 | 0.000 | 0.063 | 0.813 | 0.907 | 0.964 |
| V2 Im γ | 0.916 | 0.000 | 0.086 | 0.781 | 0.903 | 0.954 |
| V2pb Re | 0.967 | 0.001 | 0.031 | 0.909 | 0.965 | 0.984 |
| V2pb Im | 0.958 | 0.001 | 0.044 | 0.904 | 0.957 | 0.979 |

Room-main share, mean over bands and components:

| | all | low IC | mid IC | high IC |
|---|---|---|---|---|
| V4 | 0.894 | 0.727 | 0.781 | 0.853 |
| V2 | **0.925** | **0.797** | 0.905 | 0.959 |
| V3 | 0.909 | 0.828 | 0.900 | 0.919 |
| clip ILD alone | 0.876 | 0.890 | 0.889 | 0.840 |
| V2pb | 0.963 | 0.907 | 0.961 | 0.981 |

**First decision, by the rule:**
- V2 (0.925) ≥ V4 (0.894) − 0.02, and V2 is not worse in the low-IC tercile (0.797 vs 0.727) → use V2.
- Clip ILD alone is 0.876 ≥ 0.5 room-determined → add it: V3 = (Re γ_b, Im γ_b, clip ILD_b).

**Second check (Yotam 11-28, chosen after the table above was seen):** V3pb = V2pb + clip ILD, i.e. per-bin γ, time-averaged, then averaged over the band's bins; 16 bands × 3.
- Rule: use V3pb if its room share (all) ≥ V3's and it is not worse in the low-IC tercile.
- The criterion uses no downstream labels, only how much of each target the room determines, so choosing after the fact is legitimate. It is recorded here as a post-hoc choice.
- Scored from the same two-render job (23821470), by the same combination of per-component shares that gave V3 (V2pb's Re / Im + clip ILD):

| variant | room, all | low IC | mid IC | high IC | noise | interaction |
|---|---|---|---|---|---|---|
| V3 | 0.909 | 0.828 | 0.900 | 0.919 | 0.009 | 0.081 |
| **V3pb** | **0.934** | **0.901** | **0.937** | **0.934** | 0.009 | 0.057 |

Per component (all bands, from the main table): V2pb Re 0.967, Im 0.958, clip ILD 0.876.

**Final choice: V3pb (`--clip-target-variant v3pb`).** It is above V3 overall (0.934 vs 0.909) and in the low-IC tercile (0.901 vs 0.828).

## P2 weight (rule fixed before the measurement; revised 11-28 by Yotam to a continuous rule)

**Measurement:** from the dry-run smoke (job 23824481), with variant V3pb at weight 1 on the reference config:
- r = median over steps 0, 10, 20, 30 of |∇ clip term| / |∇ per-frame swap term| on the spatial encoder's parameters;
- from the `--grad-share-every` diagnostic: share = |g_term| / |g_total|, so r = share_clip / share_swap.

**Rule:** **W = 0.5 / r** (first written with a clip to [0.1, 3]; Yotam dropped the bound 11-29, see below) (`--clip-target-lambda`, relative to the per-frame swap weight). This replaces the earlier choice between 0.3 and 1, with the same target: the clip gradient about half the per-frame gradient.

**Why half:** the clip term is the same reconstruction target at a coarser time resolution. It should give the spatial encoder a gradient it can satisfy without replacing the per-frame term, which is what the method is built around. At W·r = 0.5, the clip term is about a third of the spatial encoder's swap gradient: large enough not to vanish, too small to dominate.

**Reported with the launch:** r, W, and the spectral encoder's share of the clip-term gradient.

**Measured (dry-run smoke 23824689, V3pb at W = 1, reference config, 2,560 targets):**
- |∇ clip| / |∇ per-frame swap| on the spatial encoder: 23.07 / 22.77 / 14.01 / 20.34 at steps 0 / 10 / 20 / 30.
- **r = 21.6** (median), so 0.5 / r = 0.023, **clipped to W = 0.1**.
- **The lower bound binds.** At W = 0.1, the clip gradient is about 2.2× the per-frame gradient on the spatial encoder (rule target 0.5×), so the clip term carries about 70% of the spatial encoder's swap gradient at the start.
- **Spectral encoder:** the clip term's share of its gradient at W = 1 is 0.97–1.00 (clip / swap ratio 15.5–23.5, the same order as the spatial side). The clip term is just as large there, although the clip components are 0% speech-determined (D2). **Watch the spectral-encoder leakage (spectral-on-T60 / DRR) in P2.**
- These ratios come from the first 30 steps of a fresh model in LR warm-up. The training log's `grad_share` every 500 steps shows how they evolve.
- **Launched 11-29 00:15:** `pilotc_p2v3pb_w01` (`launch_phase1.sh P2 0.1 v3pb`; config diff: only clip_target_lambda 0.1 and clip_target_variant v3pb) and `pilotc_p3_bandpool` (only dec_spat_bandpool).

## Dry-run checks (job 23824689; code/_phase1_check.py), all passed
- **Flags off:** identical to the pre-edit trainer. Same 940 state-dict keys, 24 loss terms, max |diff| 0.
- **P3:** strict load of the reference weights. Decoder memory = 129 spectral + 16 spatial tokens (was 257 spatial). The probe embedding (mean of the encoder's patch tokens, joint_spatial.patches) is identical to flags off.
- **P2 (v3pb):**
  - New keys are only clip_head.* and clip_mean / clip_std.
  - z-scored targets on a batch: mean 0.05 / −0.04 / −0.07, std 1.00 / 1.04 / 0.98.
  - The per-frame swap terms are unchanged (max |diff| 0).
- **40-step smokes** of both configs trained and saved normally.

## Results, 11-29 (single seed each; frozen; vs V1b-A′-noanc 10 ep; pass rule in decisions.md)

**Spatial encoder, test MAE (lower is better):**

| run | TDOA | T60 | DRR | C50 | ABS |
|---|---|---|---|---|---|
| V1b-A′-noanc 10 ep (reference) | 1.313 | 0.0878 | 1.471 | 0.562 | 0.0719 |
| P2 v3pb, W 0.1 (`jointcp2v3pbw01`) | 1.662 (+27%) | 0.0980 (+12%) | 1.577 (+7%) | 0.578 (+3%) | 0.0817 (+14%) |
| P3 band-pool (`jointcp3bandpool`) | 1.551 (+18%) | 0.0939 (+7%) | 1.522 (+3%) | 0.596 (+6%) | 0.0725 (+1%) |

**Speech probes (linear accuracy, %) and leakage** (the spectral encoder on the spatial tasks; a higher MAE means less room information leaks into it):

| run | SC2 | SID | ER (UA) | spec-on-T60 | spec-on-DRR | spat-on-SID |
|---|---|---|---|---|---|---|
| reference | 24.7 | 45.1 | 56.5 | 0.129 | 2.016 | 2.4 |
| P2, W 0.1 | 24.0 (−0.7) | 46.8 (+1.7) | 55.9 | 0.142 | 2.052 | 3.4 |
| P3 | 22.4 (**−2.3**) | 45.4 (+0.3) | 55.6 | 0.129 | 2.011 | 3.5 |

**Mechanism check** (cross-scene donors, swap_shufdiag.py):
- **P2:** error on the clip components, true inputs → spatial shuffled: Re 0.055 → 1.97, Im 0.067 → 2.00, ILD 0.20 → 1.87, so the cost is about 1.8 (rule ≥ 0.30). **Pass.** The spatial encoder supplies the clip target almost perfectly.
- **P3:** per-frame cos / sin IPD cost 0.328 / 0.250, mean 0.289 (rule ≥ 0.25). **Pass.**
- The per-frame target fit is unchanged in both, within 0.01 of the reference.

**Pass rule:**
- **P2 at W = 0.1 fails** (1) and (2): TDOA, T60, DRR and ABS are more than 5% worse, and nothing is ≥ 5% better. Speech (3) and the mechanism (4) pass.
- **P3 fails** (1), (2) and (3): TDOA, T60 and C50 are more than 5% worse, nothing is better, and SC2 is 2.3 points down. The mechanism (4) passes.

**Reading:**
- P2's encoder learned to reproduce the clip coherence and ILD of the room it sees, but its frozen TDOA / T60 / DRR probes got worse. The clip term (≈ 2× the per-frame gradient at this W) pulled the spatial representation toward reproducing band-averaged statistics. Those statistics are not the probes' targets.
- Seed noise is not measured for these 10-ep runs. Between C's two seeds, TDOA differed by 7% and T60 by 19%, so the T60 / DRR differences here are within noise, while P2's TDOA +27% and P3's TDOA +18% are not.
- P2 at the intended W = 0.023 (the pre-registered weight): see the next section.

## P2 at the pre-registered W = 0.023 (`pilotc_p2v3pb_w0023`, labels `jointcp2v3pbw0023_*`; trained 08:29–12:15, evals done 16:24 on 11-29)

| run | TDOA | T60 | DRR | C50 | ABS |
|---|---|---|---|---|---|
| V1b-A′-noanc 10 ep (reference) | 1.313 | 0.0878 | 1.471 | 0.562 | 0.0719 |
| P2 v3pb, W 0.023 | 1.348 (+2.7%) | 0.0878 (0.0%) | 1.504 (+2.2%) | 0.556 (−1.0%) | 0.0757 (**+5.3%**) |

| run | SC2 | SID | ER (UA) | spec-on-T60 | spec-on-DRR | spat-on-SID |
|---|---|---|---|---|---|---|
| reference | 24.7 | 45.1 | 56.5 | 0.129 | 2.016 | 2.4 |
| P2, W 0.023 | 20.9 (**−3.8**) | 45.6 (+0.5) | 53.4 | 0.152 | 2.016 | 2.9 |

**Mechanism (job 23833242):** clip components, normal → spatial shuffled: Re 0.054 → 1.96, Im 0.068 → 1.98, ILD 0.19 → 1.85 (cost ~1.8; rule ≥ 0.30). **Pass.** Per-frame cos / sin IPD shuffle cost 0.347 / 0.269 (reference 0.35 / 0.27): unchanged.

**Clip / per-frame gradient ratio every 500 steps** (no alert: always inside [0.1, 2]):

| step | 0 | 500 | 1000 | 1500 | 2000 | 2500 | 3000 | 3500 |
|---|---|---|---|---|---|---|---|---|
| spatial encoder | 0.47 | 0.95 | 0.36 | 0.50 | 0.40 | 0.26 | 0.35 | 0.38 |
| spectral encoder | 0.49 | 0.15 | 0.04 | 0.05 | 0.04 | 0.03 | 0.07 | 0.06 |

**Pass rule: FAIL** on (1) (ABS +5.3%, just over 5%), (2) (T60 0%, DRR +2.2%: no gain) and (3) (SC2 −3.8). The mechanism (4) passes.

**Reading:**
- At the intended weight the spatial side is back to the reference level (all within ~3% except ABS +5.3%), but there is no T60 / DRR gain. The clip target is learned (the mechanism passes) but adds nothing a frozen probe can use.
- The SC2 drop (−3.8) is hard to attribute to the clip term: the clip gradient on the spectral encoder was only 3–7% of the per-frame one after warm-up, and P3 (no clip term) also lost 2.3 on SC2. Seed noise on 10-ep SC2 is unmeasured; it may be larger than the 1.5-pt threshold assumes.
- Spectral leakage on T60 is lower than the reference (0.152 vs 0.129, higher = less leakage).

**W = 0.1 run, clip / per-frame gradient ratio every 500 steps:**

| step | 0 | 500 | 1000 | 1500 | 2000 | 2500 | 3000 | 3500 |
|---|---|---|---|---|---|---|---|---|
| spatial encoder | 2.04 | 2.86 | 1.51 | 1.35 | 1.52 | 0.78 | 1.21 | 1.01 |
| spectral encoder | 2.14 | 0.07 | 0.12 | 0.12 | 0.14 | 0.11 | 0.25 | 0.23 |

- The spectral encoder's large clip gradient at initialisation was transient.
- At W = 0.023 the spatial ratio should be about 0.2–0.35.
