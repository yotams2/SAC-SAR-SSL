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

**Decision, by the rule:**
- V2 (0.925) ≥ V4 (0.894) − 0.02, and V2 is not worse in the low-IC tercile (0.797 vs 0.727) → use V2.
- Clip ILD alone is 0.876 ≥ 0.5 room-determined → add it.
- **Choice: V3 = (Re γ_b, Im γ_b, clip ILD_b), 16 bands × 3.** The trainer flag is `--clip-target-variant v3`.

**Per band**, in the top band (7.5–8 kHz) and the bottom band (0–0.5 kHz):
- the band-pooled γ loses a little against the per-bin version: band 15 Re 0.86 vs 0.88, Im 0.82 vs 0.85;
- this is the expected cross-bin phase cancellation, and it is small.

V2pb (per-bin γ, then band-averaged) is the most room-determined in every column. It was not in the pre-set rule, so it is reported and not used.

## P2 weight (rule fixed before the measurement)

**Choice:** W (`--clip-target-lambda`, relative to the per-frame swap weight) ∈ {0.3, 1}.

**Measurement:** from the dry-run smoke (job 23821515), with variant V3 at W = 1 on the reference config:
- r = |∇ clip term| / |∇ per-frame swap term| on the spatial encoder's parameters (the `--grad-share-every` diagnostic: share = |g_term| / |g_total|, so r = share_clip / share_swap);
- median over steps 0, 10, 20, 30.

**Rule:** pick the W that puts W·r closest, in log ratio, to 0.5. That gives **W = 0.3 if r > 0.91, else W = 1.**

**Why 0.5:** the clip term is the same reconstruction target at a coarser time resolution. It should give the spatial encoder a gradient it can satisfy without replacing the per-frame term, which is what the method is built around. At W·r ≈ 0.5, the clip term is about a third of the spatial encoder's swap gradient: large enough not to vanish, too small to dominate. The spectral encoder's share of the clip term is reported too (expected small; the clip components are 0% speech main).
