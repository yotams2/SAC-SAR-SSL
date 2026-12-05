| run | ep | steps | LR cuts (epochs) | final lr | best ep | val Δ last 5 | val Δ last 10 | train Δ last 5 | val − train loss, ep10 → last | better fit (AIC / hold-out) | L∞ power / exp | val at 2× / 5× / 10× steps (power, 95 %) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ipd16_nosac | 30 | 11700 | 0 (—) | 4.0e-04 | 30 | +0.34 % | +1.05 % | +0.93 % | +0.323 → +0.538 | power / power | 9.140 / 9.579 | 9.367 [9.322, 9.403] / 9.273 [9.216, 9.326] / 9.228 [9.164, 9.292] |
| ipd16_sac | 30 | 11700 | 0 (—) | 4.0e-04 | 30 | +0.35 % | +0.91 % | +0.91 % | +0.311 → +0.530 | power / power | 9.314 / 9.685 | 9.494 [9.463, 9.518] / 9.415 [9.375, 9.449] / 9.379 [9.334, 9.419] |
| ipd16_sacshuf | 30 | 11700 | 0 (—) | 4.0e-04 | 30 | +0.34 % | +0.99 % | +0.92 % | +0.315 → +0.537 | power / power | 9.314 / 9.691 | 9.497 [9.461, 9.526] / 9.417 [9.371, 9.460] / 9.380 [9.329, 9.431] |
| ipd3_nosac | 30 | 11700 | 0 (—) | 4.0e-04 | 30 | +0.43 % | +0.62 % | +0.78 % | -0.013 → +0.088 | power / power | 12.796 / 12.837 | 12.801 [12.788, 12.814] / 12.797 [12.784, 12.811] / 12.796 [12.783, 12.810] |
| ipd3_sac | 30 | 11700 | 0 (—) | 4.0e-04 | 30 | +0.47 % | +1.19 % | +1.29 % | +0.017 → +0.319 | power / power | -2035.891 / 12.230 | 12.358 [1266.304, 7745902.919] / 12.155 [1381.760, 9133194.536] / 12.001 [1469.263, 10304970.238] |
| pilotC30_v2r | 30 | 11250 | cosine, no plateau (annealed to 1% of peak) | 4.0e-06 | 30 | +0.19 % | +0.84 % | +0.40 % | +0.012 → +0.128 | power / power | 6.916 / 7.084 | 6.970 [6.926, 7.004] / 6.940 [6.894, 6.983] / 6.929 [6.881, 6.976] |
| v1bA30noanc_s1 | 30 | 11250 | cosine, no plateau (annealed to 1% of peak) | 4.0e-06 | 27 | -0.00 % | +0.09 % | +0.24 % | -0.072 → +0.077 | power / power | 6.515 / 6.581 | 6.527 [6.519, 6.534] / 6.519 [6.511, 6.527] / 6.517 [6.508, 6.525] |
| v1bA30noanc_s2 | 30 | 11250 | cosine, no plateau (annealed to 1% of peak) | 4.0e-06 | 23 | +0.00 % | +0.06 % | +0.25 % | -0.046 → +0.080 | power / power | 6.525 / 6.575 | 6.531 [6.515, 6.545] / 6.527 [6.510, 6.541] / 6.526 [6.509, 6.540] |
| ipd16_nosac_2x | 15 | 11715 | 0 (—) | 4.0e-04 | 15 | +1.09 % | +3.48 % | +1.64 % | +0.119 → +0.170 | power / power | 9.145 / 9.487 | 9.332 [9.269, 9.362] / 9.249 [9.185, 9.297] / 9.212 [9.144, 9.269] |
| ipd16_sac_2x | 15 | 11715 | 0 (—) | 4.0e-04 | 15 | +1.37 % | +4.13 % | +1.88 % | +0.101 → +0.149 | power / power | 9.254 / 9.607 | 9.423 [9.368, 9.455] / 9.340 [9.278, 9.390] / 9.305 [9.240, 9.365] |
| specobj_c2_2x | 5 | 3905 | cosine, no plateau (annealed to 1% of peak) | 4.0e-06 | 5 | n/a | n/a | n/a | -0.100 → -0.100 | power / power | 2.973 / 3.071 | 3.019 [2.943, 3.035] / 2.989 [2.938, 3.018] / 2.980 [2.936, 3.013] |
| specobj_c4_2x | 5 | 3905 | cosine, no plateau (annealed to 1% of peak) | 4.0e-06 | 5 | n/a | n/a | n/a | -0.109 → -0.109 | exp / exp | 3.373 / 3.476 | 3.422 [3.272, 3.443] / 3.391 [3.302, 3.428] / 3.381 [3.313, 3.424] |

### Per-term relative val improvement, last 5 epochs (positive = lower loss)

- **ipd16_nosac**: mpg +0.08 %, mpc +1.70 %, loss +0.34 %
- **ipd16_sac**: mpg +0.10 %, mpc +1.60 %, sac +0.04 %, loss +0.35 %
- **ipd16_sacshuf**: mpg +0.08 %, mpc +1.64 %, sac -0.01 %, loss +0.34 %
- **ipd3_nosac**: mpg +0.07 %, mpc +1.51 %, loss +0.43 %
- **ipd3_sac**: mpg +0.05 %, mpc +1.88 %, sac -0.02 %, loss +0.47 %
- **pilotC30_v2r**: spec_mpg +2.13 %, spat_mpg +0.06 %, spec_mpc +3.36 %, spat_mpc +0.75 %, swap_logL +0.16 %, swap_ILD +0.02 %, swap_cosIPD +0.05 %, swap_sinIPD +0.04 %, swap +0.04 %, loss +0.19 %
- **v1bA30noanc_s1**: swap_logL +0.12 %, swap_ILD -0.00 %, swap_cosIPD -0.04 %, swap_sinIPD -0.04 %, swap -0.01 %, tsac_spec +0.02 %, tsac_spat +0.06 %, loss -0.00 %
- **v1bA30noanc_s2**: swap_logL +0.13 %, swap_ILD +0.00 %, swap_cosIPD -0.02 %, swap_sinIPD -0.04 %, swap -0.00 %, tsac_spec +0.02 %, tsac_spat +0.04 %, loss +0.00 %
- **ipd16_nosac_2x**: mpg +0.26 %, mpc +5.19 %, loss +1.09 %
- **ipd16_sac_2x**: mpg +0.30 %, mpc +6.62 %, sac +0.23 %, loss +1.37 %
- **specobj_c2_2x**: 
- **specobj_c4_2x**: 

### Fit quality (total val loss): RMSE in-sample / hold-out RMSE (fit on first 2/3 of epochs)

- ipd16_nosac: power 0.0355 / 0.0029; exp 0.0769 / 0.1482
- ipd16_sac: power 0.0280 / 0.0126; exp 0.0791 / 0.1495
- ipd16_sacshuf: power 0.0330 / 0.0070; exp 0.0767 / 0.1419
- ipd3_nosac: power 0.0217 / 0.0451; exp 0.0409 / 0.0748
- ipd3_sac: power 0.0500 / 0.1459; exp 0.0543 / 0.1915
- pilotC30_v2r: power 0.0444 / 0.0695; exp 0.1015 / 0.1558
- v1bA30noanc_s1: power 0.0115 / 0.0041; exp 0.0487 / 0.0587
- v1bA30noanc_s2: power 0.0246 / 0.0194; exp 0.0600 / 0.0666
- ipd16_nosac_2x: power 0.0188 / 0.0374; exp 0.0591 / 0.1257
- ipd16_sac_2x: power 0.0220 / 0.0515; exp 0.0765 / 0.1636
- specobj_c2_2x: power 0.0037 / 0.0084; exp 0.0044 / 0.0224
- specobj_c4_2x: power 0.0047 / 0.0170; exp 0.0029 / 0.0152
