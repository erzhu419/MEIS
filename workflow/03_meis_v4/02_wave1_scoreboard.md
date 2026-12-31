# MEIS v4 Wave 1 Scoreboard

- **Loaded result files**: `86` (`86` expected for full Wave 1: 78 T1/T3 + 8 T2 v2)
- **NaN/Inf scan**: `0`
- **Protected boundary**: `0 diff` vs `744ff24` (verify via git before commit)

## Track 1: M2-RC5 + o_inner + Pure Quotient Portals

### R1_es

| Arm | n | 4K Acc | 16K Acc | 4K Stop0 / Sel | 16K Stop0 / Sel | 16K DepthMean±Std | 16K J_rt | 16K Hop | 16K Ovr | 16K Priv |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `t1_full_asym_portal` | 3 | 55.31%±4.01 | 52.20%±4.82 | 75.0%±9.9 / 0.276±0.109 | 61.6%±20.9 / 0.204±0.100 | 3.87±0.55 (1.21±0.48) | 21.3±0.6 | 1.642±0.281 | 0.000±0.000 | 77.8%±9.0 |
| `t1_norc5_control` | 3 | 14.21%±6.04 | 13.40%±5.48 | 35.3%±4.9 / 0.051±0.014 | 40.1%±7.6 / 0.061±0.025 | 3.99±0.20 (1.56±0.05) | 16.0±0.0 | 0.000±0.000 | 0.000±0.000 | 25.3%±10.9 |
| `t1_rc5_oinner` | 3 | 21.24%±11.47 | 20.49%±10.92 | 42.0%±16.5 / 0.165±0.095 | 47.4%±19.2 / 0.212±0.112 | 4.44±0.66 (1.70±0.30) | 16.0±0.0 | 0.000±0.000 | 0.000±0.000 | 22.6%±16.0 |
| `t1_rc5_only` | 3 | 29.31%±5.30 | 30.92%±4.01 | 36.5%±23.0 / 0.182±0.259 | 42.3%±26.6 / 0.203±0.271 | 3.86±0.58 (1.37±0.39) | 16.0±0.0 | 0.000±0.000 | 0.000±0.000 | 60.4%±7.4 |
| `t1_sham` | 3 | 39.34%±8.48 | 30.63%±13.06 | 63.8%±13.2 / 0.299±0.138 | 44.7%±17.6 / 0.154±0.114 | 4.04±0.40 (1.54±0.24) | 22.7±0.6 | 0.224±0.007 | 0.000±0.000 | 41.3%±18.2 |
| `t1_sham_wkeep` | 3 | 47.02%±6.68 | 40.62%±4.19 | 71.4%±14.4 / 0.422±0.197 | 56.5%±16.7 / 0.327±0.213 | 4.15±0.35 (1.62±0.17) | 22.0±0.0 | 0.569±0.124 | 0.000±0.000 | 56.4%±6.4 |

### R3

| Arm | n | 4K Acc | 16K Acc | 16K CausalΔ | 16K CopySpur | 16K B/D/E/F | 16K J_rt | 16K Hop | 16K Depth |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `t1_full_asym_portal` | 3 | 89.98%±2.81 | 72.09%±4.97 | 0.598±0.072 | 0.041±0.007 | 81.3%±3.7/86.3%±8.8/52.4%±4.4/78.9%±11.0 | 21.0±0.0 | 1.029±0.108 | 3.70±0.03 |
| `t1_full_asym_portal_warm` | 3 | 90.91%±2.63 | 74.82%±4.97 | 0.630±0.070 | 0.051±0.011 | 82.4%±7.3/87.4%±8.3/58.5%±4.9/79.7%±11.0 | 21.3±0.6 | 0.921±0.115 | 3.73±0.08 |
| `t1_rc5_only` | 3 | 87.94%±2.18 | 80.52%±5.19 | 0.743±0.096 | 0.023±0.012 | 90.9%±5.6/87.5%±13.3/64.5%±11.9/84.9%±15.6 | 16.0±0.0 | 0.000±0.000 | 3.80±0.06 |
| `t1_sham` | 3 | 90.19%±2.66 | 82.73%±4.16 | 0.739±0.099 | 0.031±0.005 | 90.0%±5.9/94.5%±5.6/66.6%±10.2/88.5%±7.0 | 21.7±0.6 | 1.033±0.111 | 3.79±0.05 |
| `t1_sham_wkeep` | 3 | 89.02%±2.97 | 80.51%±2.94 | 0.695±0.088 | 0.041±0.042 | 89.9%±2.4/94.9%±4.1/59.2%±6.2/90.0%±7.5 | 21.0±0.0 | 0.870±0.057 | 3.79±0.02 |

### R6 (16K real frozen Qwen2.5-1.5B)

| Arm | n | 4K FreshHit | 4K CopyAcc | 4K Margin | 16K FreshHit | 16K CopyAcc | 16K Margin | 16K Hop | 16K J_rt | eff_o_inner / scope |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `t1_full_asym_portal` | 3 | 51.56%±29.12 | 46.35%±30.38 | 9.99±1.26 | 60.16%±25.90 | 59.90%±26.29 | 8.18±0.82 | 0.082±0.070 | 18.7±0.6 | `False/route_only` |
| `t1_rc5_only` | 3 | 54.69%±25.06 | 45.31%±27.34 | 9.37±1.00 | 61.98%±22.44 | 61.20%±22.97 | 7.98±0.83 | 0.000±0.000 | 16.0±0.0 | `False/route_only` |

## Track 3A: Continuous Radial PDE / Event-Clock Multi-Shell + Aufhebung Ring (Hardened R2_Gate3_Stress)

| Arm | n | 4K Overall | 16K Overall | 32K Overall | 16K Global | 16K RetA | 16K StayB | 16K Unrel | 16K d_collat | 16K Rec(RetA/StayB) | 32K RetA/StayB | MatchDrift | Filler4→32K | Params |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `a4_single_shell` | 3 | 80.37%±0.29 | 67.15%±1.47 | 48.73%±1.76 | 76.4%±3.7 | 20.5%±2.7 | 67.1%±1.3 | 72.4%±1.8 | 0.004±0.017 | 0.00±0.00/0.00±0.00 | 14.0%±0.6/55.4%±2.6 | 0.0000±0.0000 | 0.6105±0.0407 | 19049 |
| `cms_periodic_clock` | 3 | 67.42%±1.21 | 37.34%±1.27 | 27.99%±0.28 | 14.7%±1.5 | 7.8%±2.4 | 30.6%±4.0 | 14.1%±1.9 | -0.002±0.007 | 0.00±0.00/0.00±0.00 | 7.8%±1.5/12.8%±3.5 | 0.1570±0.0101 | 0.5911±0.0089 | 22156 |
| `pde_4shell_aufhebung` | 3 | 98.89%±0.54 | 96.19%±0.29 | 76.95%±1.37 | 96.3%±1.9 | 99.0%±0.7 | 98.3%±1.5 | 90.9%±0.9 | 0.018±0.021 | 1.00±0.00/0.00±0.00 | 95.0%±1.3/70.2%±2.7 | 0.0000±0.0000 | 0.3915±0.0187 | 22433 |
| `pde_4shell_no_aufhebung` | 3 | 82.65%±0.63 | 77.54%±0.29 | 59.73%±0.83 | 93.2%±1.3 | 52.9%±4.7 | 39.3%±2.4 | 89.9%±1.2 | -0.087±0.009 | 0.00±0.00/0.00±0.00 | 38.8%±3.2/24.6%±3.0 | 0.0000±0.0000 | 0.4244±0.0101 | 22433 |
| `pde_4shell_nosalience` | 3 | 98.83%±0.35 | 87.83%±1.42 | 54.98%±1.86 | 82.4%±4.9 | 98.3%±0.0 | 84.9%±3.1 | 74.0%±3.4 | -0.004±0.024 | 1.00±0.00/0.00±0.00 | 79.1%±0.6/30.4%±2.3 | 0.0000±0.0000 | 0.7422±0.0374 | 22177 |
| `pde_8shell_aufhebung` | 3 | 98.83%±0.49 | 96.42%±0.20 | 79.52%±0.63 | 97.9%±0.3 | 99.0%±0.9 | 97.3%±0.3 | 92.5%±1.5 | 0.008±0.014 | 1.00±0.00/0.00±0.00 | 95.5%±0.9/72.9%±3.2 | 0.0000±0.0000 | 0.3353±0.0178 | 26945 |

## Track 3B: Mixed-Curvature Continuum (R3/R4) & 4-Center MoE + Bloom Sketch (R5)

### 3B-1: R3 Mixed-Curvature

| Arm | n | 4K Acc | 16K Acc | 16K J_rt | 16K Hop | 16K Learned c | 16K Chart Weights |
|---|---:|---:|---:|---:|---:|---|---|
| `t3b_mixed_curv` | 3 | 95.49%±1.39 | 93.73%±1.17 | 20.0±0.0 | 0.000±0.000 | `[0.000148,0.1212,0.5815,2.767]` | `[0.002,0.001,0.996,0.001]` |
| `t3b_mixed_curv_portal` | 3 | 96.95%±1.55 | 95.63%±0.70 | 24.0±0.0 | 0.072±0.026 | `[0.0001482,0.1213,0.5952,2.768]` | `[0.002,0.001,0.996,0.001]` |

### 3B-1: R4 Mixed-Curvature

| Arm | n | 4K Acc | 16K Acc | 16K J_rt | 16K Hop | 16K Learned c | 16K Chart Weights |
|---|---:|---:|---:|---:|---:|---|---|
| `t3b_mixed_curv` | 3 | 25.04%±16.09 | 18.92%±7.63 | 20.0±0.0 | 0.000±0.000 | `[0.0001331,0.1214,1.027,2.81]` | `[0.022,0.013,0.941,0.025]` |
| `t3b_mixed_curv_portal` | 3 | 48.35%±9.28 | 35.03%±8.19 | 25.7±0.6 | 0.000±0.000 | `[0.0001349,0.122,1.025,2.805]` | `[0.008,0.004,0.983,0.006]` |

### 3B-2: R5 4-Center MoE Meta + Learned Redacted NeuralBloomSketch

| Arm | n | 4K HV_15 | 4K HV_7 | 4K HV_2 | 16K HV_15 | 16K HV_7 | 16K HV_2 | 16K WorstFloor15 | 16K delta_H | 16K Acc | 16K EffCenters | 16K PairCos | 16K J_rt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `t3b_moe_decoupled_full` | 3 | 0.2488±0.0369 | 0.2052±0.0156 | 0.2052±0.0156 | 0.2375±0.0437 | 0.2025±0.0287 | 0.2025±0.0287 | 0.2461±0.0450 | 0.0000±0.0000 | 44.99%±2.28 | 3.12±0.12 | 0.0006±0.0003 | 22.0±0.0 |
| `t3b_moe_learned_bloom` | 3 | 0.0122±0.0024 | 0.0115±0.0020 | 0.0115±0.0020 | 0.0216±0.0054 | 0.0211±0.0054 | 0.0211±0.0054 | 0.1283±0.0311 | 0.0000±0.0000 | 41.86%±3.09 | 3.32±0.51 | 0.0005±0.0001 | 22.0±0.0 |
| `t3b_moe_only` | 3 | 0.0001±0.0002 | 0.0001±0.0002 | 0.0001±0.0002 | 0.0000±0.0001 | 0.0000±0.0001 | 0.0000±0.0001 | 0.0098±0.0169 | 0.0000±0.0000 | 2.81%±1.77 | 3.08±0.68 | 0.0015±0.0004 | 22.0±0.0 |

## Track 2: RoPE Recompression / Re-Prefill (2A) & Split-K + CUDA-Graph + Offload Systems (2B)

### Track 2A: Real Frozen Qwen2.5 Reader Evaluation

| Job | Suite | Len | Method | Policy | n | Exact/Score | PairedBoth | Reaffirm | Revise | Unrel | PageRec | CompactLen | Refill ms | Route ms | Recomp ms | Dec ms | PeakMB | MaxRel | MaxAbs |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `t2a_1p5b_longmemeval_ku` | `longmemeval_ku` | 8192 | `snapkv` | `baseline_physical_pos` | 75 | 49.33% | N/A | N/A | N/A | N/A | 95.8% | N/A | 0.0 | 0.0 | 0.0 | 37.5 | 3237 | 8158 | 8158 |
| `t2a_1p5b_longmemeval_ku` | `longmemeval_ku` | 8192 | `snapkv` | `recomp_head_adaptive` | 75 | 45.33% | N/A | N/A | N/A | N/A | 95.8% | N/A | 0.0 | 0.0 | 527.4 | 71.0 | 3237 | 8132 | 8132 |
| `t2a_1p5b_longmemeval_ku` | `longmemeval_ku` | 8192 | `snapkv` | `recomp_reprefill_selected` | 75 | 46.67% | N/A | N/A | N/A | N/A | 86.3% | 2624 | 145.5 | 113.5 | 0.0 | 23.3 | 3310 | 2720 | 2720 |
| `t2a_1p5b_longmemeval_ku` | `longmemeval_ku` | 8192 | `quest_hiertree` | `baseline_physical_pos` | 75 | 52.00% | N/A | N/A | N/A | N/A | 99.6% | N/A | 0.0 | 0.0 | 0.0 | 67.6 | 3494 | 8162 | 8162 |
| `t2a_1p5b_longmemeval_ku` | `longmemeval_ku` | 8192 | `quest_hiertree` | `recomp_head_adaptive` | 75 | 44.00% | N/A | N/A | N/A | N/A | 99.6% | N/A | 0.0 | 0.0 | 1045.4 | 170.1 | 3314 | 8158 | 8158 |
| `t2a_1p5b_longmemeval_ku` | `longmemeval_ku` | 8192 | `quest_hiertree` | `recomp_reprefill_selected` | 75 | 53.33% | N/A | N/A | N/A | N/A | 80.0% | 2624 | 144.0 | 239.8 | 0.0 | 23.4 | 3310 | 2720 | 2720 |
| `t2a_1p5b_longmemeval_ku` | `longmemeval_ku` | 16384 | `snapkv` | `baseline_physical_pos` | 78 | 57.69% | N/A | N/A | N/A | N/A | 94.1% | N/A | 0.0 | 0.0 | 0.0 | 68.8 | 3519 | 16354 | 16354 |
| `t2a_1p5b_longmemeval_ku` | `longmemeval_ku` | 16384 | `snapkv` | `recomp_head_adaptive` | 78 | 52.56% | N/A | N/A | N/A | N/A | 94.1% | N/A | 0.0 | 0.0 | 935.3 | 125.5 | 3519 | 16324 | 16324 |
| `t2a_1p5b_longmemeval_ku` | `longmemeval_ku` | 16384 | `snapkv` | `recomp_reprefill_selected` | 78 | 60.26% | N/A | N/A | N/A | N/A | 77.7% | 2624 | 143.9 | 204.3 | 0.0 | 41.1 | 3551 | 2722 | 2722 |
| `t2a_1p5b_longmemeval_ku` | `longmemeval_ku` | 16384 | `quest_hiertree` | `baseline_physical_pos` | 78 | 46.15% | N/A | N/A | N/A | N/A | 99.4% | N/A | 0.0 | 0.0 | 0.0 | 113.7 | 3735 | 16354 | 16354 |
| `t2a_1p5b_longmemeval_ku` | `longmemeval_ku` | 16384 | `quest_hiertree` | `recomp_head_adaptive` | 78 | 42.31% | N/A | N/A | N/A | N/A | 99.2% | N/A | 0.0 | 0.0 | 1844.4 | 279.4 | 3556 | 16351 | 16351 |
| `t2a_1p5b_longmemeval_ku` | `longmemeval_ku` | 16384 | `quest_hiertree` | `recomp_reprefill_selected` | 78 | 58.97% | N/A | N/A | N/A | N/A | 65.1% | 2624 | 147.4 | 296.4 | 0.0 | 39.6 | 3551 | 2722 | 2722 |
| `t2a_1p5b_nolima` | `nolima` | 4096 | `snapkv` | `baseline_physical_pos` | 100 | 5.00% | N/A | N/A | N/A | N/A | 80.0% | N/A | 0.0 | 0.0 | 0.0 | 43.3 | 3093 | 3982 | 3982 |
| `t2a_1p5b_nolima` | `nolima` | 4096 | `snapkv` | `recomp_head_adaptive` | 100 | 5.00% | N/A | N/A | N/A | N/A | 80.0% | N/A | 0.0 | 0.0 | 81.2 | 65.7 | 3103 | 3964 | 3964 |
| `t2a_1p5b_nolima` | `nolima` | 4096 | `snapkv` | `recomp_reprefill_selected` | 100 | 9.00% | N/A | N/A | N/A | N/A | 80.0% | 2667 | 146.4 | 65.9 | 0.0 | 30.3 | 3186 | 2750 | 2750 |
| `t2a_1p5b_nolima` | `nolima` | 4096 | `quest_hiertree` | `baseline_physical_pos` | 100 | 5.00% | N/A | N/A | N/A | N/A | 80.0% | N/A | 0.0 | 0.0 | 0.0 | 107.1 | 3369 | 3967 | 3967 |
| `t2a_1p5b_nolima` | `nolima` | 4096 | `quest_hiertree` | `recomp_head_adaptive` | 100 | 8.00% | N/A | N/A | N/A | N/A | 80.0% | N/A | 0.0 | 0.0 | 729.6 | 412.0 | 3191 | 3971 | 3971 |
| `t2a_1p5b_nolima` | `nolima` | 4096 | `quest_hiertree` | `recomp_reprefill_selected` | 100 | 11.00% | N/A | N/A | N/A | N/A | 80.0% | 2667 | 153.0 | 230.6 | 0.0 | 30.7 | 3186 | 2751 | 2751 |
| `t2a_1p5b_nolima` | `nolima` | 16384 | `snapkv` | `baseline_physical_pos` | 100 | 1.00% | N/A | N/A | N/A | N/A | 100.0% | N/A | 0.0 | 0.0 | 0.0 | 94.6 | 3517 | 16256 | 16256 |
| `t2a_1p5b_nolima` | `nolima` | 16384 | `snapkv` | `recomp_head_adaptive` | 100 | 1.00% | N/A | N/A | N/A | N/A | 100.0% | N/A | 0.0 | 0.0 | 65.9 | 113.3 | 3517 | 16252 | 16252 |
| `t2a_1p5b_nolima` | `nolima` | 16384 | `snapkv` | `recomp_reprefill_selected` | 100 | 7.00% | N/A | N/A | N/A | N/A | 90.0% | 2667 | 156.6 | 223.2 | 0.0 | 31.1 | 3551 | 2749 | 2749 |
| `t2a_1p5b_nolima` | `nolima` | 16384 | `quest_hiertree` | `baseline_physical_pos` | 100 | 5.00% | N/A | N/A | N/A | N/A | 100.0% | N/A | 0.0 | 0.0 | 0.0 | 128.9 | 3733 | 16253 | 16253 |
| `t2a_1p5b_nolima` | `nolima` | 16384 | `quest_hiertree` | `recomp_head_adaptive` | 100 | 3.00% | N/A | N/A | N/A | N/A | 100.0% | N/A | 0.0 | 0.0 | 739.9 | 452.5 | 3555 | 16254 | 16254 |
| `t2a_1p5b_nolima` | `nolima` | 16384 | `quest_hiertree` | `recomp_reprefill_selected` | 100 | 11.00% | N/A | N/A | N/A | N/A | 76.0% | 2667 | 161.6 | 291.2 | 0.0 | 30.5 | 3551 | 2752 | 2752 |
| `t2a_1p5b_r6_evicted` | `r6_evicted` | 4096 | `oracle_page` | `baseline_physical_pos` | 64 | 92.19% | 87.50% | 93.75% | 90.62% | 92.19% | 100.0% | N/A | 0.0 | 0.0 | 0.0 | 32.5 | 3087 | 4130 | 4130 |
| `t2a_1p5b_r6_evicted` | `r6_evicted` | 4096 | `oracle_page` | `recomp_contiguous_all` | 64 | 79.69% | 64.06% | 78.12% | 81.25% | 78.12% | 100.0% | N/A | 0.0 | 0.0 | 349.4 | 66.0 | 3079 | 674 | 674 |
| `t2a_1p5b_r6_evicted` | `r6_evicted` | 4096 | `oracle_page` | `recomp_remote_pack_to_tail` | 64 | 92.97% | 85.94% | 93.75% | 92.19% | 84.38% | 100.0% | N/A | 0.0 | 0.0 | 204.8 | 53.0 | 3078 | 4130 | 4130 |
| `t2a_1p5b_r6_evicted` | `r6_evicted` | 4096 | `oracle_page` | `recomp_reprefill_selected` | 64 | 95.31% | 90.62% | 96.88% | 93.75% | 96.88% | 100.0% | 640 | 50.7 | 0.0 | 0.0 | 22.4 | 3096 | 674 | 674 |
| `t2a_1p5b_r6_evicted` | `r6_evicted` | 16384 | `oracle_page` | `baseline_physical_pos` | 64 | 56.25% | 31.25% | 54.69% | 57.81% | 50.00% | 100.0% | N/A | 0.0 | 0.0 | 0.0 | 52.6 | 3453 | 16418 | 16418 |
| `t2a_1p5b_r6_evicted` | `r6_evicted` | 16384 | `oracle_page` | `recomp_contiguous_all` | 64 | 35.94% | 10.94% | 42.19% | 29.69% | 37.50% | 100.0% | N/A | 0.0 | 0.0 | 608.6 | 111.2 | 3444 | 674 | 674 |
| `t2a_1p5b_r6_evicted` | `r6_evicted` | 16384 | `oracle_page` | `recomp_remote_pack_to_tail` | 64 | 60.16% | 40.62% | 62.50% | 57.81% | 54.69% | 100.0% | N/A | 0.0 | 0.0 | 378.4 | 94.8 | 3444 | 16418 | 16418 |
| `t2a_1p5b_r6_evicted` | `r6_evicted` | 16384 | `oracle_page` | `recomp_reprefill_selected` | 64 | 97.66% | 95.31% | 98.44% | 96.88% | 100.00% | 100.0% | 640 | 57.3 | 0.0 | 0.0 | 37.1 | 3461 | 674 | 674 |
| `t2a_1p5b_r6_retained` | `r6_retained` | 4096 | `oracle_page` | `baseline_physical_pos` | 64 | 93.75% | 89.06% | 95.31% | 92.19% | 92.19% | 100.0% | N/A | 0.0 | 0.0 | 0.0 | 30.1 | 3087 | 4130 | 4130 |
| `t2a_1p5b_r6_retained` | `r6_retained` | 4096 | `oracle_page` | `recomp_contiguous_all` | 64 | 80.47% | 64.06% | 79.69% | 81.25% | 78.12% | 100.0% | N/A | 0.0 | 0.0 | 329.8 | 61.0 | 3079 | 674 | 674 |
| `t2a_1p5b_r6_retained` | `r6_retained` | 4096 | `oracle_page` | `recomp_remote_pack_to_tail` | 64 | 92.97% | 85.94% | 93.75% | 92.19% | 84.38% | 100.0% | N/A | 0.0 | 0.0 | 164.8 | 48.6 | 3078 | 4130 | 4130 |
| `t2a_1p5b_r6_retained` | `r6_retained` | 4096 | `oracle_page` | `recomp_reprefill_selected` | 64 | 95.31% | 90.62% | 96.88% | 93.75% | 96.88% | 100.0% | 640 | 59.4 | 0.0 | 0.0 | 21.3 | 3095 | 674 | 674 |
| `t2a_1p5b_r6_retained` | `r6_retained` | 16384 | `oracle_page` | `baseline_physical_pos` | 64 | 57.03% | 32.81% | 57.81% | 56.25% | 50.78% | 100.0% | N/A | 0.0 | 0.0 | 0.0 | 28.5 | 3453 | 16418 | 16418 |
| `t2a_1p5b_r6_retained` | `r6_retained` | 16384 | `oracle_page` | `recomp_contiguous_all` | 64 | 37.50% | 14.06% | 43.75% | 31.25% | 39.84% | 100.0% | N/A | 0.0 | 0.0 | 321.2 | 58.3 | 3444 | 674 | 674 |
| `t2a_1p5b_r6_retained` | `r6_retained` | 16384 | `oracle_page` | `recomp_remote_pack_to_tail` | 64 | 60.94% | 43.75% | 65.62% | 56.25% | 54.69% | 100.0% | N/A | 0.0 | 0.0 | 182.0 | 47.4 | 3444 | 16418 | 16418 |
| `t2a_1p5b_r6_retained` | `r6_retained` | 16384 | `oracle_page` | `recomp_reprefill_selected` | 64 | 97.66% | 95.31% | 98.44% | 96.88% | 100.00% | 100.0% | 640 | 41.0 | 0.0 | 0.0 | 20.1 | 3461 | 674 | 674 |
| `t2a_3b_r6_evicted` | `r6_evicted` | 4096 | `oracle_page` | `baseline_physical_pos` | 64 | 88.28% | 76.56% | 87.50% | 89.06% | 87.50% | 100.0% | N/A | 0.0 | 0.0 | 0.0 | 43.8 | 6174 | 4130 | 4130 |
| `t2a_3b_r6_evicted` | `r6_evicted` | 4096 | `oracle_page` | `recomp_contiguous_all` | 64 | 86.72% | 76.56% | 84.38% | 89.06% | 84.38% | 100.0% | N/A | 0.0 | 0.0 | 497.3 | 90.6 | 6162 | 674 | 674 |
| `t2a_3b_r6_evicted` | `r6_evicted` | 4096 | `oracle_page` | `recomp_remote_pack_to_tail` | 64 | 89.06% | 78.12% | 89.06% | 89.06% | 87.50% | 100.0% | N/A | 0.0 | 0.0 | 298.1 | 73.9 | 6162 | 4130 | 4130 |
| `t2a_3b_r6_evicted` | `r6_evicted` | 4096 | `oracle_page` | `recomp_reprefill_selected` | 64 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.0% | 640 | 50.2 | 0.0 | 0.0 | 30.1 | 6185 | 674 | 674 |
| `t2a_3b_r6_evicted` | `r6_evicted` | 16384 | `oracle_page` | `baseline_physical_pos` | 64 | 59.38% | 35.94% | 59.38% | 59.38% | 54.69% | 100.0% | N/A | 0.0 | 0.0 | 0.0 | 59.0 | 6645 | 16418 | 16418 |
| `t2a_3b_r6_evicted` | `r6_evicted` | 16384 | `oracle_page` | `recomp_contiguous_all` | 64 | 55.47% | 32.81% | 54.69% | 56.25% | 48.44% | 100.0% | N/A | 0.0 | 0.0 | 684.7 | 122.8 | 6633 | 674 | 674 |
| `t2a_3b_r6_evicted` | `r6_evicted` | 16384 | `oracle_page` | `recomp_remote_pack_to_tail` | 64 | 49.22% | 25.00% | 45.31% | 53.12% | 35.94% | 100.0% | N/A | 0.0 | 0.0 | 382.0 | 93.4 | 6633 | 16418 | 16418 |
| `t2a_3b_r6_evicted` | `r6_evicted` | 16384 | `oracle_page` | `recomp_reprefill_selected` | 64 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.0% | 640 | 56.4 | 0.0 | 0.0 | 40.4 | 6655 | 674 | 674 |
| `t2a_3b_r6_retained` | `r6_retained` | 4096 | `oracle_page` | `baseline_physical_pos` | 64 | 89.06% | 79.69% | 87.50% | 90.62% | 86.72% | 100.0% | N/A | 0.0 | 0.0 | 0.0 | 37.1 | 6174 | 4130 | 4130 |
| `t2a_3b_r6_retained` | `r6_retained` | 4096 | `oracle_page` | `recomp_contiguous_all` | 64 | 88.28% | 78.12% | 85.94% | 90.62% | 86.72% | 100.0% | N/A | 0.0 | 0.0 | 427.1 | 76.7 | 6162 | 674 | 674 |
| `t2a_3b_r6_retained` | `r6_retained` | 4096 | `oracle_page` | `recomp_remote_pack_to_tail` | 64 | 91.41% | 82.81% | 90.62% | 92.19% | 89.84% | 100.0% | N/A | 0.0 | 0.0 | 247.3 | 61.0 | 6162 | 4130 | 4130 |
| `t2a_3b_r6_retained` | `r6_retained` | 4096 | `oracle_page` | `recomp_reprefill_selected` | 64 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.0% | 640 | 48.8 | 0.0 | 0.0 | 26.0 | 6185 | 674 | 674 |
| `t2a_3b_r6_retained` | `r6_retained` | 16384 | `oracle_page` | `baseline_physical_pos` | 64 | 60.16% | 39.06% | 60.94% | 59.38% | 54.69% | 100.0% | N/A | 0.0 | 0.0 | 0.0 | 36.2 | 6645 | 16418 | 16418 |
| `t2a_3b_r6_retained` | `r6_retained` | 16384 | `oracle_page` | `recomp_contiguous_all` | 64 | 55.47% | 31.25% | 53.12% | 57.81% | 46.88% | 100.0% | N/A | 0.0 | 0.0 | 423.1 | 75.7 | 6633 | 674 | 674 |
| `t2a_3b_r6_retained` | `r6_retained` | 16384 | `oracle_page` | `recomp_remote_pack_to_tail` | 64 | 53.12% | 26.56% | 46.88% | 59.38% | 39.84% | 100.0% | N/A | 0.0 | 0.0 | 248.3 | 60.8 | 6633 | 16418 | 16418 |
| `t2a_3b_r6_retained` | `r6_retained` | 16384 | `oracle_page` | `recomp_reprefill_selected` | 64 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.0% | 640 | 47.3 | 0.0 | 0.0 | 25.9 | 6655 | 674 | 674 |

### Track 2B: All-Layer Decode Systems Benchmark (Exclusive RTX 3080 Ti, BF16)

| Shape | Len | K | Method | Status | Graph | Total ms | Speedup vs dense | Step ms | Route ms | Attn ms | PCIe ms | Alloc MB | Peak MB | VRAM cut | HitRate |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen1.5b` | 16384 | 4 | `dense_sdpa` | OK | False | 2.18 | 1.00× | 2.17 | 0.00 | 2.07 | 0.00 | 466.1 | 466.5 | 1.00× | None |
| `qwen1.5b` | 16384 | 4 | `pytorch_eager_sparse` | OK | False | 37.73 | 0.06× | 37.70 | 22.51 | 14.46 | 0.00 | 484.7 | 494.5 | 0.96× | None |
| `qwen1.5b` | 16384 | 4 | `triton_sparse_gpu` | OK | True | 0.74 | 2.96× | 0.73 | 0.24 | 0.49 | 0.00 | 485.7 | 485.7 | 0.96× | None |
| `qwen1.5b` | 16384 | 4 | `triton_sparse_cpu_offload_cold` | OK | True | 9.93 | 0.22× | 9.92 | 0.27 | 2.93 | 3.81 | 149.5 | 149.5 | 3.12× | 0.0 |
| `qwen1.5b` | 16384 | 4 | `triton_sparse_cpu_offload_75` | OK | True | 7.43 | 0.29× | 7.41 | 0.26 | 2.98 | 1.19 | 149.5 | 149.5 | 3.12× | 0.75 |
| `qwen1.5b` | 16384 | 4 | `triton_sparse_cpu_offload_90` | OK | True | 6.69 | 0.33× | 6.67 | 0.26 | 2.91 | 0.63 | 149.5 | 149.5 | 3.12× | 0.9 |
| `qwen1.5b` | 16384 | 8 | `dense_sdpa` | OK | False | 1.40 | 1.00× | 1.39 | 0.00 | 1.32 | 0.00 | 466.1 | 466.5 | 1.00× | None |
| `qwen1.5b` | 16384 | 8 | `pytorch_eager_sparse` | OK | False | 36.50 | 0.04× | 36.47 | 21.76 | 13.89 | 0.00 | 484.7 | 504.8 | 0.96× | None |
| `qwen1.5b` | 16384 | 8 | `triton_sparse_gpu` | OK | True | 0.82 | 1.71× | 0.81 | 0.32 | 0.48 | 0.00 | 486.1 | 486.1 | 0.96× | None |
| `qwen1.5b` | 16384 | 8 | `triton_sparse_cpu_offload_cold` | OK | True | 14.00 | 0.10× | 13.99 | 0.36 | 2.99 | 7.37 | 149.8 | 149.9 | 3.11× | 0.0 |
| `qwen1.5b` | 16384 | 8 | `triton_sparse_cpu_offload_75` | OK | True | 8.77 | 0.16× | 8.75 | 0.35 | 2.97 | 2.08 | 149.8 | 149.9 | 3.11× | 0.75 |
| `qwen1.5b` | 16384 | 8 | `triton_sparse_cpu_offload_90` | OK | True | 7.55 | 0.18× | 7.53 | 0.35 | 2.94 | 1.00 | 149.8 | 149.9 | 3.11× | 0.9 |
| `qwen1.5b` | 16384 | 16 | `dense_sdpa` | OK | False | 1.60 | 1.00× | 1.59 | 0.00 | 1.52 | 0.00 | 466.1 | 466.5 | 1.00× | None |
| `qwen1.5b` | 16384 | 16 | `pytorch_eager_sparse` | OK | False | 40.62 | 0.04× | 40.59 | 24.09 | 15.99 | 0.00 | 484.7 | 513.0 | 0.96× | None |
| `qwen1.5b` | 16384 | 16 | `triton_sparse_gpu` | OK | True | 1.02 | 1.57× | 1.01 | 0.40 | 0.61 | 0.00 | 486.5 | 486.5 | 0.96× | None |
| `qwen1.5b` | 16384 | 16 | `triton_sparse_cpu_offload_cold` | OK | True | 21.74 | 0.07× | 21.73 | 0.45 | 3.02 | 14.42 | 150.2 | 150.3 | 3.10× | 0.0 |
| `qwen1.5b` | 16384 | 16 | `triton_sparse_cpu_offload_75` | OK | True | 11.24 | 0.14× | 11.22 | 0.43 | 3.01 | 3.84 | 150.2 | 150.3 | 3.10× | 0.75 |
| `qwen1.5b` | 16384 | 16 | `triton_sparse_cpu_offload_90` | OK | True | 8.96 | 0.18× | 8.94 | 0.44 | 2.99 | 1.73 | 150.2 | 150.3 | 3.10× | 0.9 |
| `qwen1.5b` | 32768 | 4 | `dense_sdpa` | OK | False | 2.14 | 1.00× | 2.14 | 0.00 | 2.07 | 0.00 | 914.1 | 914.4 | 1.00× | None |
| `qwen1.5b` | 32768 | 4 | `pytorch_eager_sparse` | OK | False | 43.52 | 0.05× | 43.48 | 28.08 | 14.53 | 0.00 | 951.5 | 961.3 | 0.96× | None |
| `qwen1.5b` | 32768 | 4 | `triton_sparse_gpu` | OK | True | 0.69 | 3.12× | 0.68 | 0.26 | 0.41 | 0.00 | 952.1 | 952.1 | 0.96× | None |
| `qwen1.5b` | 32768 | 4 | `triton_sparse_cpu_offload_cold` | OK | True | 10.23 | 0.21× | 10.21 | 0.34 | 3.00 | 3.85 | 168.0 | 168.1 | 5.44× | 0.0 |
| `qwen1.5b` | 32768 | 4 | `triton_sparse_cpu_offload_75` | OK | True | 7.64 | 0.28× | 7.62 | 0.33 | 2.99 | 1.19 | 168.0 | 168.1 | 5.44× | 0.75 |
| `qwen1.5b` | 32768 | 4 | `triton_sparse_cpu_offload_90` | OK | True | 6.97 | 0.31× | 6.96 | 0.33 | 2.96 | 0.64 | 168.0 | 168.1 | 5.44× | 0.9 |
| `qwen1.5b` | 32768 | 8 | `dense_sdpa` | OK | False | 2.14 | 1.00× | 2.13 | 0.00 | 2.06 | 0.00 | 914.1 | 914.4 | 1.00× | None |
| `qwen1.5b` | 32768 | 8 | `pytorch_eager_sparse` | OK | False | 41.41 | 0.05× | 41.38 | 26.65 | 13.88 | 0.00 | 951.5 | 971.6 | 0.96× | None |
| `qwen1.5b` | 32768 | 8 | `triton_sparse_gpu` | OK | True | 0.86 | 2.49× | 0.85 | 0.38 | 0.47 | 0.00 | 952.5 | 952.5 | 0.96× | None |
| `qwen1.5b` | 32768 | 8 | `triton_sparse_cpu_offload_cold` | OK | True | 15.26 | 0.14× | 15.24 | 0.44 | 3.24 | 7.90 | 168.4 | 168.5 | 5.43× | 0.0 |
| `qwen1.5b` | 32768 | 8 | `triton_sparse_cpu_offload_75` | OK | True | 12.77 | 0.17× | 12.75 | 0.43 | 4.32 | 2.93 | 168.4 | 168.5 | 5.43× | 0.75 |
| `qwen1.5b` | 32768 | 8 | `triton_sparse_cpu_offload_90` | OK | True | 12.61 | 0.17× | 12.58 | 0.45 | 4.91 | 1.61 | 168.4 | 168.5 | 5.43× | 0.9 |
| `qwen1.5b` | 32768 | 16 | `dense_sdpa` | OK | False | 2.21 | 1.00× | 2.20 | 0.00 | 2.10 | 0.00 | 914.1 | 914.4 | 1.00× | None |
| `qwen1.5b` | 32768 | 16 | `pytorch_eager_sparse` | OK | False | 44.12 | 0.05× | 44.11 | 28.16 | 15.43 | 0.00 | 951.5 | 979.7 | 0.96× | None |
| `qwen1.5b` | 32768 | 16 | `triton_sparse_gpu` | OK | True | 1.07 | 2.06× | 1.06 | 0.51 | 0.55 | 0.00 | 953.2 | 953.2 | 0.96× | None |
| `qwen1.5b` | 32768 | 16 | `triton_sparse_cpu_offload_cold` | OK | True | 22.12 | 0.10× | 22.10 | 0.57 | 3.06 | 14.34 | 169.2 | 169.2 | 5.40× | 0.0 |
| `qwen1.5b` | 32768 | 16 | `triton_sparse_cpu_offload_75` | OK | True | 11.71 | 0.19× | 11.69 | 0.55 | 3.04 | 3.84 | 169.2 | 169.2 | 5.40× | 0.75 |
| `qwen1.5b` | 32768 | 16 | `triton_sparse_cpu_offload_90` | OK | True | 9.46 | 0.23× | 9.45 | 0.60 | 3.04 | 1.72 | 169.2 | 169.2 | 5.40× | 0.9 |
| `qwen1.5b` | 65536 | 4 | `dense_sdpa` | OK | False | 3.21 | 1.00× | 3.20 | 0.00 | 3.13 | 0.00 | 1810.1 | 1810.4 | 1.00× | None |
| `qwen1.5b` | 65536 | 4 | `pytorch_eager_sparse` | OK | False | 42.27 | 0.08× | 42.25 | 27.56 | 13.92 | 0.00 | 1884.9 | 1894.7 | 0.96× | None |
| `qwen1.5b` | 65536 | 4 | `triton_sparse_gpu` | OK | True | 0.68 | 4.69× | 0.68 | 0.26 | 0.41 | 0.00 | 1885.9 | 1885.9 | 0.96× | None |
| `qwen1.5b` | 65536 | 4 | `triton_sparse_cpu_offload_cold` | OK | True | 10.16 | 0.32× | 10.15 | 0.34 | 2.97 | 3.84 | 205.8 | 205.8 | 8.80× | 0.0 |
| `qwen1.5b` | 65536 | 4 | `triton_sparse_cpu_offload_75` | OK | True | 11.10 | 0.29× | 11.07 | 0.35 | 4.41 | 1.74 | 205.8 | 205.8 | 8.80× | 0.75 |
| `qwen1.5b` | 65536 | 4 | `triton_sparse_cpu_offload_90` | OK | True | 6.99 | 0.46× | 6.97 | 0.33 | 2.99 | 0.65 | 205.8 | 205.8 | 8.80× | 0.9 |
| `qwen1.5b` | 65536 | 8 | `dense_sdpa` | OK | False | 3.21 | 1.00× | 3.20 | 0.00 | 3.13 | 0.00 | 1810.1 | 1810.4 | 1.00× | None |
| `qwen1.5b` | 65536 | 8 | `pytorch_eager_sparse` | OK | False | 41.81 | 0.08× | 41.78 | 26.87 | 13.94 | 0.00 | 1884.9 | 1905.0 | 0.96× | None |
| `qwen1.5b` | 65536 | 8 | `triton_sparse_gpu` | OK | True | 0.79 | 4.06× | 0.78 | 0.37 | 0.41 | 0.00 | 1886.5 | 1886.5 | 0.96× | None |
| `qwen1.5b` | 65536 | 8 | `triton_sparse_cpu_offload_cold` | OK | True | 14.26 | 0.22× | 14.25 | 0.42 | 3.02 | 7.39 | 206.3 | 206.4 | 8.77× | 0.0 |
| `qwen1.5b` | 65536 | 8 | `triton_sparse_cpu_offload_75` | OK | True | 9.14 | 0.35× | 9.12 | 0.46 | 3.02 | 2.08 | 206.3 | 206.4 | 8.77× | 0.75 |
| `qwen1.5b` | 65536 | 8 | `triton_sparse_cpu_offload_90` | OK | True | 7.98 | 0.40× | 7.97 | 0.46 | 3.03 | 1.02 | 206.3 | 206.4 | 8.77× | 0.9 |
| `qwen1.5b` | 65536 | 16 | `dense_sdpa` | OK | False | 3.20 | 1.00× | 3.20 | 0.00 | 3.13 | 0.00 | 1810.1 | 1810.4 | 1.00× | None |
| `qwen1.5b` | 65536 | 16 | `pytorch_eager_sparse` | OK | False | 42.39 | 0.08× | 42.38 | 27.14 | 14.81 | 0.00 | 1884.9 | 1913.1 | 0.96× | None |
| `qwen1.5b` | 65536 | 16 | `triton_sparse_gpu` | OK | True | 1.09 | 2.95× | 1.08 | 0.53 | 0.54 | 0.00 | 1887.2 | 1887.2 | 0.96× | None |
| `qwen1.5b` | 65536 | 16 | `triton_sparse_cpu_offload_cold` | OK | True | 22.28 | 0.14× | 22.26 | 0.59 | 3.09 | 14.47 | 207.1 | 207.1 | 8.74× | 0.0 |
| `qwen1.5b` | 65536 | 16 | `triton_sparse_cpu_offload_75` | OK | True | 11.88 | 0.27× | 11.86 | 0.65 | 3.07 | 3.86 | 207.1 | 207.1 | 8.74× | 0.75 |
| `qwen1.5b` | 65536 | 16 | `triton_sparse_cpu_offload_90` | OK | True | 9.65 | 0.33× | 9.63 | 0.65 | 3.08 | 1.74 | 207.1 | 207.1 | 8.74× | 0.9 |
| `qwen1.5b` | 131072 | 4 | `dense_sdpa` | OK | False | 5.47 | 1.00× | 5.46 | 0.00 | 5.40 | 0.00 | 3602.1 | 3602.5 | 1.00× | None |
| `qwen1.5b` | 131072 | 4 | `pytorch_eager_sparse` | OK | False | 46.56 | 0.12× | 46.53 | 31.74 | 13.99 | 0.00 | 3751.8 | 3761.7 | 0.96× | None |
| `qwen1.5b` | 131072 | 4 | `triton_sparse_gpu` | OK | True | 0.75 | 7.34× | 0.74 | 0.32 | 0.41 | 0.00 | 3752.8 | 3752.8 | 0.96× | None |
| `qwen1.5b` | 131072 | 4 | `triton_sparse_cpu_offload_cold` | OK | True | 11.09 | 0.49× | 11.07 | 0.41 | 3.24 | 4.16 | 281.0 | 281.1 | 12.82× | 0.0 |
| `qwen1.5b` | 131072 | 4 | `triton_sparse_cpu_offload_75` | OK | True | 10.37 | 0.53× | 10.34 | 0.41 | 4.09 | 1.61 | 281.0 | 281.1 | 12.82× | 0.75 |
| `qwen1.5b` | 131072 | 4 | `triton_sparse_cpu_offload_90` | OK | True | 7.14 | 0.77× | 7.12 | 0.40 | 3.02 | 0.66 | 281.0 | 281.1 | 12.82× | 0.9 |
| `qwen1.5b` | 131072 | 8 | `dense_sdpa` | OK | False | 5.48 | 1.00× | 5.47 | 0.00 | 5.40 | 0.00 | 3602.1 | 3602.5 | 1.00× | None |
| `qwen1.5b` | 131072 | 8 | `pytorch_eager_sparse` | OK | False | 46.63 | 0.12× | 46.61 | 31.74 | 13.90 | 0.00 | 3751.8 | 3771.9 | 0.96× | None |
| `qwen1.5b` | 131072 | 8 | `triton_sparse_gpu` | OK | True | 0.86 | 6.40× | 0.85 | 0.43 | 0.41 | 0.00 | 3753.4 | 3753.4 | 0.96× | None |
| `qwen1.5b` | 131072 | 8 | `triton_sparse_cpu_offload_cold` | OK | True | 19.88 | 0.28× | 19.86 | 0.57 | 4.25 | 10.24 | 281.6 | 281.6 | 12.79× | 0.0 |
| `qwen1.5b` | 131072 | 8 | `triton_sparse_cpu_offload_75` | OK | True | 14.99 | 0.37× | 14.95 | 0.56 | 5.05 | 3.39 | 281.6 | 281.6 | 12.79× | 0.75 |
| `qwen1.5b` | 131072 | 8 | `triton_sparse_cpu_offload_90` | OK | True | 8.08 | 0.68× | 8.06 | 0.53 | 3.05 | 1.02 | 281.6 | 281.6 | 12.79× | 0.9 |
| `qwen1.5b` | 131072 | 16 | `dense_sdpa` | OK | False | 5.50 | 1.00× | 5.49 | 0.00 | 5.42 | 0.00 | 3602.1 | 3602.5 | 1.00× | None |
| `qwen1.5b` | 131072 | 16 | `pytorch_eager_sparse` | OK | False | 46.84 | 0.12× | 46.83 | 31.69 | 14.71 | 0.00 | 3751.8 | 3780.1 | 0.96× | None |
| `qwen1.5b` | 131072 | 16 | `triton_sparse_gpu` | OK | True | 1.22 | 4.51× | 1.21 | 0.67 | 0.54 | 0.00 | 3754.5 | 3754.5 | 0.96× | None |
| `qwen1.5b` | 131072 | 16 | `triton_sparse_cpu_offload_cold` | OK | True | 29.18 | 0.19× | 29.15 | 0.87 | 4.08 | 18.77 | 282.7 | 282.7 | 12.74× | 0.0 |
| `qwen1.5b` | 131072 | 16 | `triton_sparse_cpu_offload_75` | OK | True | 12.04 | 0.46× | 12.02 | 0.81 | 3.06 | 3.83 | 282.7 | 282.7 | 12.74× | 0.75 |
| `qwen1.5b` | 131072 | 16 | `triton_sparse_cpu_offload_90` | OK | True | 9.91 | 0.56× | 9.89 | 0.81 | 3.11 | 1.77 | 282.7 | 282.7 | 12.74× | 0.9 |
| `qwen1.5b` | 262144 | 4 | `dense_sdpa` | OK | False | 9.79 | 1.00× | 9.78 | 0.00 | 9.71 | 0.00 | 7186.1 | 7186.5 | 1.00× | None |
| `qwen1.5b` | 262144 | 4 | `pytorch_eager_sparse` | OK | False | 46.60 | 0.21× | 46.57 | 31.75 | 14.03 | 0.00 | 7485.5 | 7495.3 | 0.96× | None |
| `qwen1.5b` | 262144 | 4 | `triton_sparse_gpu` | OK | True | 0.75 | 13.11× | 0.74 | 0.32 | 0.42 | 0.00 | 7486.0 | 7486.0 | 0.96× | None |
| `qwen1.5b` | 262144 | 4 | `triton_sparse_cpu_offload_cold` | OK | True | 11.87 | 0.82× | 11.85 | 0.42 | 3.46 | 4.47 | 430.9 | 430.9 | 16.68× | 0.0 |
| `qwen1.5b` | 262144 | 4 | `triton_sparse_cpu_offload_75` | OK | True | 7.63 | 1.28× | 7.61 | 0.40 | 2.98 | 1.19 | 430.9 | 430.9 | 16.68× | 0.75 |
| `qwen1.5b` | 262144 | 4 | `triton_sparse_cpu_offload_90` | OK | True | 6.98 | 1.40× | 6.97 | 0.40 | 2.96 | 0.64 | 430.9 | 430.9 | 16.68× | 0.9 |
| `qwen1.5b` | 262144 | 8 | `dense_sdpa` | OK | False | 9.77 | 1.00× | 9.76 | 0.00 | 9.70 | 0.00 | 7186.1 | 7186.5 | 1.00× | None |
| `qwen1.5b` | 262144 | 8 | `pytorch_eager_sparse` | OK | False | 79.47 | 0.12× | 79.42 | 53.61 | 23.92 | 0.00 | 7485.5 | 7504.8 | 0.96× | None |
| `qwen1.5b` | 262144 | 8 | `triton_sparse_gpu` | OK | True | 0.91 | 10.70× | 0.90 | 0.48 | 0.41 | 0.00 | 7486.7 | 7486.7 | 0.96× | None |
| `qwen1.5b` | 262144 | 8 | `triton_sparse_cpu_offload_cold` | OK | True | 14.48 | 0.67× | 14.46 | 0.59 | 3.03 | 7.43 | 431.6 | 431.7 | 16.65× | 0.0 |
| `qwen1.5b` | 262144 | 8 | `triton_sparse_cpu_offload_75` | OK | True | 9.29 | 1.05× | 9.27 | 0.57 | 3.04 | 2.10 | 431.6 | 431.7 | 16.65× | 0.75 |
| `qwen1.5b` | 262144 | 8 | `triton_sparse_cpu_offload_90` | OK | True | 8.04 | 1.21× | 8.03 | 0.57 | 3.02 | 1.02 | 431.6 | 431.7 | 16.65× | 0.9 |
| `qwen1.5b` | 262144 | 16 | `dense_sdpa` | OK | False | 9.76 | 1.00× | 9.75 | 0.00 | 9.69 | 0.00 | 7186.1 | 7186.5 | 1.00× | None |
| `qwen1.5b` | 262144 | 16 | `pytorch_eager_sparse` | OK | False | 59.43 | 0.16× | 59.39 | 40.16 | 18.23 | 0.00 | 7485.5 | 7513.8 | 0.96× | None |
| `qwen1.5b` | 262144 | 16 | `triton_sparse_gpu` | OK | True | 1.26 | 7.76× | 1.25 | 0.70 | 0.55 | 0.00 | 7487.8 | 7487.8 | 0.96× | None |
| `qwen1.5b` | 262144 | 16 | `triton_sparse_cpu_offload_cold` | OK | True | 24.17 | 0.40× | 24.15 | 0.89 | 3.30 | 15.56 | 432.7 | 432.8 | 16.61× | 0.0 |
| `qwen1.5b` | 262144 | 16 | `triton_sparse_cpu_offload_75` | OK | True | 12.09 | 0.81× | 12.07 | 0.86 | 3.07 | 3.87 | 432.7 | 432.8 | 16.61× | 0.75 |
| `qwen1.5b` | 262144 | 16 | `triton_sparse_cpu_offload_90` | OK | True | 9.75 | 1.00× | 9.73 | 0.86 | 3.04 | 1.73 | 432.7 | 432.8 | 16.61× | 0.9 |
| `qwen3b` | 16384 | 4 | `dense_sdpa` | OK | False | 2.76 | 1.00× | 2.75 | 0.00 | 2.62 | 0.00 | 599.8 | 600.3 | 1.00× | None |
| `qwen3b` | 16384 | 4 | `pytorch_eager_sparse` | OK | False | 47.94 | 0.06× | 47.92 | 28.45 | 18.82 | 0.00 | 623.7 | 636.8 | 0.96× | None |
| `qwen3b` | 16384 | 4 | `triton_sparse_gpu` | OK | True | 0.96 | 2.88× | 0.95 | 0.33 | 0.62 | 0.00 | 624.8 | 624.8 | 0.96× | None |
| `qwen3b` | 16384 | 4 | `triton_sparse_cpu_offload_cold` | OK | True | 12.87 | 0.21× | 12.85 | 0.37 | 3.77 | 4.90 | 192.7 | 192.7 | 3.11× | 0.0 |
| `qwen3b` | 16384 | 4 | `triton_sparse_cpu_offload_75` | OK | True | 9.43 | 0.29× | 9.41 | 0.36 | 3.73 | 1.49 | 192.7 | 192.7 | 3.11× | 0.75 |
| `qwen3b` | 16384 | 4 | `triton_sparse_cpu_offload_90` | OK | True | 8.63 | 0.32× | 8.61 | 0.36 | 3.72 | 0.79 | 192.7 | 192.7 | 3.11× | 0.9 |
| `qwen3b` | 16384 | 8 | `dense_sdpa` | OK | False | 1.90 | 1.00× | 1.89 | 0.00 | 1.81 | 0.00 | 599.8 | 600.3 | 1.00× | None |
| `qwen3b` | 16384 | 8 | `pytorch_eager_sparse` | OK | False | 46.19 | 0.04× | 46.18 | 27.46 | 18.18 | 0.00 | 623.7 | 650.4 | 0.96× | None |
| `qwen3b` | 16384 | 8 | `triton_sparse_gpu` | OK | True | 1.01 | 1.89× | 1.00 | 0.44 | 0.56 | 0.00 | 625.4 | 625.4 | 0.96× | None |
| `qwen3b` | 16384 | 8 | `triton_sparse_cpu_offload_cold` | OK | True | 18.99 | 0.10× | 18.97 | 0.48 | 4.00 | 9.92 | 193.3 | 193.4 | 3.10× | 0.0 |
| `qwen3b` | 16384 | 8 | `triton_sparse_cpu_offload_75` | OK | True | 13.38 | 0.14× | 13.35 | 0.47 | 4.49 | 3.12 | 193.3 | 193.4 | 3.10× | 0.75 |
| `qwen3b` | 16384 | 8 | `triton_sparse_cpu_offload_90` | OK | True | 9.93 | 0.19× | 9.91 | 0.51 | 3.80 | 1.28 | 193.3 | 193.4 | 3.10× | 0.9 |
| `qwen3b` | 16384 | 16 | `dense_sdpa` | OK | False | 1.85 | 1.00× | 1.84 | 0.00 | 1.76 | 0.00 | 599.8 | 600.3 | 1.00× | None |
| `qwen3b` | 16384 | 16 | `pytorch_eager_sparse` | OK | False | 46.38 | 0.04× | 46.37 | 26.52 | 19.32 | 0.00 | 623.7 | 662.9 | 0.96× | None |
| `qwen3b` | 16384 | 16 | `triton_sparse_gpu` | OK | True | 1.25 | 1.47× | 1.25 | 0.55 | 0.69 | 0.00 | 626.1 | 626.1 | 0.96× | None |
| `qwen3b` | 16384 | 16 | `triton_sparse_cpu_offload_cold` | OK | True | 28.17 | 0.07× | 28.15 | 0.60 | 3.85 | 18.53 | 194.0 | 194.1 | 3.09× | 0.0 |
| `qwen3b` | 16384 | 16 | `triton_sparse_cpu_offload_75` | OK | True | 14.61 | 0.13× | 14.59 | 0.59 | 3.82 | 4.90 | 194.0 | 194.1 | 3.09× | 0.75 |
| `qwen3b` | 16384 | 16 | `triton_sparse_cpu_offload_90` | OK | True | 11.76 | 0.16× | 11.74 | 0.66 | 3.81 | 2.20 | 194.0 | 194.1 | 3.09× | 0.9 |
| `qwen3b` | 32768 | 4 | `dense_sdpa` | OK | False | 2.75 | 1.00× | 2.75 | 0.00 | 2.67 | 0.00 | 1175.8 | 1176.3 | 1.00× | None |
| `qwen3b` | 32768 | 4 | `pytorch_eager_sparse` | OK | False | 52.42 | 0.05× | 52.40 | 33.76 | 18.07 | 0.00 | 1223.9 | 1237.0 | 0.96× | None |
| `qwen3b` | 32768 | 4 | `triton_sparse_gpu` | OK | True | 0.91 | 3.02× | 0.91 | 0.37 | 0.53 | 0.00 | 1225.7 | 1225.7 | 0.96× | None |
| `qwen3b` | 32768 | 4 | `triton_sparse_cpu_offload_cold` | OK | True | 13.08 | 0.21× | 13.07 | 0.48 | 3.77 | 4.90 | 217.7 | 217.7 | 5.40× | 0.0 |
| `qwen3b` | 32768 | 4 | `triton_sparse_cpu_offload_75` | OK | True | 11.01 | 0.25× | 10.99 | 0.46 | 4.29 | 1.70 | 217.7 | 217.7 | 5.40× | 0.75 |
| `qwen3b` | 32768 | 4 | `triton_sparse_cpu_offload_90` | OK | True | 8.92 | 0.31× | 8.90 | 0.46 | 3.74 | 0.81 | 217.7 | 217.7 | 5.40× | 0.9 |
| `qwen3b` | 32768 | 8 | `dense_sdpa` | OK | False | 2.75 | 1.00× | 2.74 | 0.00 | 2.66 | 0.00 | 1175.8 | 1176.3 | 1.00× | None |
| `qwen3b` | 32768 | 8 | `pytorch_eager_sparse` | OK | False | 77.09 | 0.04× | 77.04 | 49.33 | 25.91 | 0.00 | 1223.9 | 1250.5 | 0.96× | None |
| `qwen3b` | 32768 | 8 | `triton_sparse_gpu` | OK | True | 1.22 | 2.25× | 1.21 | 0.59 | 0.62 | 0.00 | 1226.3 | 1226.3 | 0.96× | None |
| `qwen3b` | 32768 | 8 | `triton_sparse_cpu_offload_cold` | OK | True | 18.48 | 0.15× | 18.46 | 0.55 | 3.85 | 9.46 | 218.3 | 218.4 | 5.39× | 0.0 |
| `qwen3b` | 32768 | 8 | `triton_sparse_cpu_offload_75` | OK | True | 12.12 | 0.23× | 12.10 | 0.52 | 3.95 | 2.74 | 218.3 | 218.4 | 5.39× | 0.75 |
| `qwen3b` | 32768 | 8 | `triton_sparse_cpu_offload_90` | OK | True | 10.89 | 0.25× | 10.87 | 0.62 | 4.04 | 1.35 | 218.3 | 218.4 | 5.39× | 0.9 |
| `qwen3b` | 32768 | 16 | `dense_sdpa` | OK | False | 2.77 | 1.00× | 2.76 | 0.00 | 2.68 | 0.00 | 1175.8 | 1176.3 | 1.00× | None |
| `qwen3b` | 32768 | 16 | `pytorch_eager_sparse` | OK | False | 53.18 | 0.05× | 53.17 | 33.07 | 19.57 | 0.00 | 1223.9 | 1263.0 | 0.96× | None |
| `qwen3b` | 32768 | 16 | `triton_sparse_gpu` | OK | True | 1.48 | 1.87× | 1.47 | 0.77 | 0.70 | 0.00 | 1227.6 | 1227.6 | 0.96× | None |
| `qwen3b` | 32768 | 16 | `triton_sparse_cpu_offload_cold` | OK | True | 28.88 | 0.10× | 28.86 | 0.85 | 3.91 | 18.44 | 219.6 | 219.6 | 5.35× | 0.0 |
| `qwen3b` | 32768 | 16 | `triton_sparse_cpu_offload_75` | OK | True | 15.52 | 0.18× | 15.51 | 0.80 | 3.88 | 4.93 | 219.6 | 219.6 | 5.35× | 0.75 |
| `qwen3b` | 32768 | 16 | `triton_sparse_cpu_offload_90` | OK | True | 12.66 | 0.22× | 12.64 | 0.92 | 3.86 | 2.21 | 219.6 | 219.6 | 5.35× | 0.9 |
| `qwen3b` | 65536 | 4 | `dense_sdpa` | OK | False | 4.12 | 1.00× | 4.11 | 0.00 | 4.03 | 0.00 | 2327.8 | 2328.3 | 1.00× | None |
| `qwen3b` | 65536 | 4 | `pytorch_eager_sparse` | OK | False | 57.90 | 0.07× | 57.86 | 37.33 | 19.68 | 0.00 | 2424.0 | 2437.1 | 0.96× | None |
| `qwen3b` | 65536 | 4 | `triton_sparse_gpu` | OK | True | 0.92 | 4.48× | 0.91 | 0.37 | 0.54 | 0.00 | 2425.1 | 2425.1 | 0.96× | None |
| `qwen3b` | 65536 | 4 | `triton_sparse_cpu_offload_cold` | OK | True | 13.24 | 0.31× | 13.23 | 0.47 | 3.82 | 4.96 | 265.2 | 265.2 | 8.78× | 0.0 |
| `qwen3b` | 65536 | 4 | `triton_sparse_cpu_offload_75` | OK | True | 9.85 | 0.42× | 9.84 | 0.46 | 3.81 | 1.52 | 265.2 | 265.2 | 8.78× | 0.75 |
| `qwen3b` | 65536 | 4 | `triton_sparse_cpu_offload_90` | OK | True | 8.96 | 0.46× | 8.95 | 0.46 | 3.76 | 0.81 | 265.2 | 265.2 | 8.78× | 0.9 |
| `qwen3b` | 65536 | 8 | `dense_sdpa` | OK | False | 4.12 | 1.00× | 4.12 | 0.00 | 4.04 | 0.00 | 2327.8 | 2328.3 | 1.00× | None |
| `qwen3b` | 65536 | 8 | `pytorch_eager_sparse` | OK | False | 52.53 | 0.08× | 52.51 | 33.73 | 18.21 | 0.00 | 2424.0 | 2450.6 | 0.96× | None |
| `qwen3b` | 65536 | 8 | `triton_sparse_gpu` | OK | True | 1.11 | 3.72× | 1.10 | 0.57 | 0.53 | 0.00 | 2426.0 | 2426.0 | 0.96× | None |
| `qwen3b` | 65536 | 8 | `triton_sparse_cpu_offload_cold` | OK | True | 19.72 | 0.21× | 19.70 | 0.62 | 4.07 | 10.13 | 266.2 | 266.2 | 8.75× | 0.0 |
| `qwen3b` | 65536 | 8 | `triton_sparse_cpu_offload_75` | OK | True | 11.98 | 0.34× | 11.96 | 0.69 | 3.85 | 2.66 | 266.2 | 266.2 | 8.75× | 0.75 |
| `qwen3b` | 65536 | 8 | `triton_sparse_cpu_offload_90` | OK | True | 11.04 | 0.37× | 11.02 | 0.69 | 4.08 | 1.37 | 266.2 | 266.2 | 8.75× | 0.9 |
| `qwen3b` | 65536 | 16 | `dense_sdpa` | OK | False | 4.11 | 1.00× | 4.11 | 0.00 | 4.03 | 0.00 | 2327.8 | 2328.3 | 1.00× | None |
| `qwen3b` | 65536 | 16 | `pytorch_eager_sparse` | OK | False | 52.96 | 0.08× | 52.95 | 32.98 | 19.44 | 0.00 | 2424.0 | 2463.1 | 0.96× | None |
| `qwen3b` | 65536 | 16 | `triton_sparse_gpu` | OK | True | 1.55 | 2.66× | 1.54 | 0.84 | 0.70 | 0.00 | 2427.3 | 2427.3 | 0.96× | None |
| `qwen3b` | 65536 | 16 | `triton_sparse_cpu_offload_cold` | OK | True | 29.14 | 0.14× | 29.12 | 0.91 | 3.92 | 18.66 | 267.4 | 267.5 | 8.70× | 0.0 |
| `qwen3b` | 65536 | 16 | `triton_sparse_cpu_offload_75` | OK | True | 15.72 | 0.26× | 15.70 | 1.01 | 3.90 | 4.93 | 267.4 | 267.5 | 8.70× | 0.75 |
| `qwen3b` | 65536 | 16 | `triton_sparse_cpu_offload_90` | OK | True | 14.14 | 0.29× | 14.12 | 1.01 | 4.32 | 2.45 | 267.4 | 267.5 | 8.70× | 0.9 |
| `qwen3b` | 131072 | 4 | `dense_sdpa` | OK | False | 7.07 | 1.00× | 7.06 | 0.00 | 6.98 | 0.00 | 4631.8 | 4632.3 | 1.00× | None |
| `qwen3b` | 131072 | 4 | `pytorch_eager_sparse` | OK | False | 58.34 | 0.12× | 58.33 | 39.81 | 17.96 | 0.00 | 4825.2 | 4838.4 | 0.96× | None |
| `qwen3b` | 131072 | 4 | `triton_sparse_gpu` | OK | True | 1.00 | 7.04× | 1.00 | 0.46 | 0.54 | 0.00 | 4827.4 | 4827.4 | 0.96× | None |
| `qwen3b` | 131072 | 4 | `triton_sparse_cpu_offload_cold` | OK | True | 13.31 | 0.53× | 13.29 | 0.57 | 3.80 | 4.98 | 362.8 | 362.8 | 12.77× | 0.0 |
| `qwen3b` | 131072 | 4 | `triton_sparse_cpu_offload_75` | OK | True | 11.62 | 0.61× | 11.60 | 0.57 | 4.47 | 1.79 | 362.8 | 362.8 | 12.77× | 0.75 |
| `qwen3b` | 131072 | 4 | `triton_sparse_cpu_offload_90` | OK | True | 9.12 | 0.78× | 9.10 | 0.56 | 3.79 | 0.83 | 362.8 | 362.8 | 12.77× | 0.9 |
| `qwen3b` | 131072 | 8 | `dense_sdpa` | OK | False | 7.03 | 1.00× | 7.02 | 0.00 | 6.95 | 0.00 | 4631.8 | 4632.3 | 1.00× | None |
| `qwen3b` | 131072 | 8 | `pytorch_eager_sparse` | OK | False | 59.76 | 0.12× | 59.74 | 40.64 | 18.49 | 0.00 | 4825.2 | 4850.9 | 0.96× | None |
| `qwen3b` | 131072 | 8 | `triton_sparse_gpu` | OK | True | 1.20 | 5.88× | 1.19 | 0.66 | 0.53 | 0.00 | 4828.3 | 4828.3 | 0.96× | None |
| `qwen3b` | 131072 | 8 | `triton_sparse_cpu_offload_cold` | OK | True | 18.70 | 0.38× | 18.68 | 0.81 | 3.84 | 9.48 | 363.7 | 363.8 | 12.73× | 0.0 |
| `qwen3b` | 131072 | 8 | `triton_sparse_cpu_offload_75` | OK | True | 13.60 | 0.52× | 13.58 | 0.80 | 4.36 | 3.05 | 363.7 | 363.8 | 12.73× | 0.75 |
| `qwen3b` | 131072 | 8 | `triton_sparse_cpu_offload_90` | OK | True | 10.63 | 0.66× | 10.61 | 0.79 | 3.87 | 1.32 | 363.7 | 363.8 | 12.73× | 0.9 |
| `qwen3b` | 131072 | 16 | `dense_sdpa` | OK | False | 7.07 | 1.00× | 7.06 | 0.00 | 6.98 | 0.00 | 4631.8 | 4632.3 | 1.00× | None |
| `qwen3b` | 131072 | 16 | `pytorch_eager_sparse` | OK | False | 60.41 | 0.12× | 60.40 | 40.05 | 19.81 | 0.00 | 4825.2 | 4864.0 | 0.96× | None |
| `qwen3b` | 131072 | 16 | `triton_sparse_gpu` | OK | True | 1.75 | 4.03× | 1.75 | 1.05 | 0.69 | 0.00 | 4830.2 | 4830.2 | 0.96× | None |
| `qwen3b` | 131072 | 16 | `triton_sparse_cpu_offload_cold` | OK | True | 48.00 | 0.15× | 47.96 | 1.39 | 6.73 | 30.31 | 365.6 | 365.7 | 12.67× | 0.0 |
| `qwen3b` | 131072 | 16 | `triton_sparse_cpu_offload_75` | OK | True | 26.09 | 0.27× | 26.05 | 1.31 | 6.68 | 8.13 | 365.6 | 365.7 | 12.67× | 0.75 |
| `qwen3b` | 131072 | 16 | `triton_sparse_cpu_offload_90` | OK | True | 19.86 | 0.36× | 19.83 | 1.30 | 6.15 | 3.44 | 365.6 | 365.7 | 12.67× | 0.9 |
| `qwen3b` | 262144 | 4 | `dense_sdpa` | OK | False | 12.64 | 1.00× | 12.63 | 0.00 | 12.52 | 0.00 | 9239.8 | 9240.3 | 1.00× | None |
| `qwen3b` | 262144 | 4 | `pytorch_eager_sparse` | OK | False | 99.35 | 0.13× | 99.29 | 67.21 | 29.68 | 0.00 | 9625.8 | 9638.9 | 0.96× | None |
| `qwen3b` | 262144 | 4 | `triton_sparse_gpu` | OK | True | 1.01 | 12.54× | 1.00 | 0.46 | 0.53 | 0.00 | 9625.4 | 9625.4 | 0.96× | None |
| `qwen3b` | 262144 | 4 | `triton_sparse_cpu_offload_cold` | OK | True | 14.15 | 0.89× | 14.13 | 0.58 | 4.06 | 5.29 | 554.4 | 554.4 | 16.67× | 0.0 |
| `qwen3b` | 262144 | 4 | `triton_sparse_cpu_offload_75` | OK | True | 9.85 | 1.28× | 9.83 | 0.56 | 3.77 | 1.53 | 554.4 | 554.4 | 16.67× | 0.75 |
| `qwen3b` | 262144 | 4 | `triton_sparse_cpu_offload_90` | OK | True | 9.33 | 1.35× | 9.32 | 0.56 | 3.89 | 0.85 | 554.4 | 554.4 | 16.67× | 0.9 |
| `qwen3b` | 262144 | 8 | `dense_sdpa` | OK | False | 12.57 | 1.00× | 12.56 | 0.00 | 12.48 | 0.00 | 9239.8 | 9240.3 | 1.00× | None |
| `qwen3b` | 262144 | 8 | `pytorch_eager_sparse` | OK | False | 100.97 | 0.12× | 100.92 | 67.92 | 30.53 | 0.00 | 9625.8 | 9651.4 | 0.96× | None |
| `qwen3b` | 262144 | 8 | `triton_sparse_gpu` | OK | True | 1.27 | 9.92× | 1.25 | 0.72 | 0.53 | 0.00 | 9626.6 | 9626.6 | 0.96× | None |
| `qwen3b` | 262144 | 8 | `triton_sparse_cpu_offload_cold` | OK | True | 18.91 | 0.66× | 18.89 | 0.89 | 3.88 | 9.55 | 555.6 | 555.7 | 16.63× | 0.0 |
| `qwen3b` | 262144 | 8 | `triton_sparse_cpu_offload_75` | OK | True | 12.18 | 1.03× | 12.17 | 0.87 | 3.87 | 2.68 | 555.6 | 555.7 | 16.63× | 0.75 |
| `qwen3b` | 262144 | 8 | `triton_sparse_cpu_offload_90` | OK | True | 10.69 | 1.18× | 10.67 | 0.87 | 3.88 | 1.32 | 555.6 | 555.7 | 16.63× | 0.9 |
| `qwen3b` | 262144 | 16 | `dense_sdpa` | OK | False | 12.54 | 1.00× | 12.53 | 0.00 | 12.45 | 0.00 | 9239.8 | 9240.3 | 1.00× | None |
| `qwen3b` | 262144 | 16 | `pytorch_eager_sparse` | OK | False | 59.18 | 0.21× | 59.17 | 39.10 | 19.54 | 0.00 | 9625.8 | 9664.5 | 0.96× | None |
| `qwen3b` | 262144 | 16 | `triton_sparse_gpu` | OK | True | 1.82 | 6.90× | 1.81 | 1.11 | 0.69 | 0.00 | 9628.5 | 9628.5 | 0.96× | None |
| `qwen3b` | 262144 | 16 | `triton_sparse_cpu_offload_cold` | OK | True | 29.57 | 0.42× | 29.55 | 1.34 | 3.98 | 18.57 | 557.5 | 557.5 | 16.57× | 0.0 |
| `qwen3b` | 262144 | 16 | `triton_sparse_cpu_offload_75` | OK | True | 16.12 | 0.78× | 16.10 | 1.35 | 3.92 | 4.96 | 557.5 | 557.5 | 16.57× | 0.75 |
| `qwen3b` | 262144 | 16 | `triton_sparse_cpu_offload_90` | OK | True | 13.15 | 0.95× | 13.13 | 1.35 | 3.91 | 2.23 | 557.5 | 557.5 | 16.57× | 0.9 |

## Wave 1 Gate Summary & Honest P1 Caveats

### Gate Verdict Table

| Track | Status | Evidence |
|---|---|---|
| Track 1 (M2-RC5 + o_inner + Portals) | **PARTIAL** | R1_es 16K `52.20%` vs `sham_wkeep` `40.62%` (wins Acc/Priv, trails Sel 0.204 vs 0.327); R3 16K `72.09%` vs `rc5_only` `80.52%` (honest negative without mixed curvature); R6 high seed variance (`±22–26%`). |
| Track 3A (PDE Event-Clock + Aufhebung) | **PASS** | Hardened R2_Gate3_Stress 16K `96.19%` vs single-shell `67.15%` (`+29.0 pp` 16K, `+28.2 pp` 32K; 8-shell 32K `79.52%`); `MatchDrift=0.0000` on all PDE arms. |
| Track 3B-1 (Mixed-Curvature) | **PASS** | R3 16K `t3b_mixed_curv_portal` `95.63%` (`+15.1 pp` vs T1 `rc5_only`); R4 portals add `+23.3 pp` (4K) / `+16.1 pp` (16K) over non-portal mixed-curvature. |
| Track 3B-2 (4-Center MoE + Bloom + Decoupled) | **PASS** | R5 16K `HV_15` `0.2375` (`0.0000` MoE-only → `0.0216` Bloom → `0.2375` decoupled full; `Acc 44.99%` vs `2.81%`). |
| Track 2A (RoPE Recomp / Re-Prefill) | **PASS** | `recomp_reprefill_selected` hits 97.66% (1.5B) / 100.00% (3B) on R6 16K (+40–41 pp, paired 95.3%–100%), beats baseline on LongMemEval-KU (`ans_substr`) & NoLiMa (`1%→7%`, `4%→11%`) with 1.7×–4.2× faster decode; pure RoPE shift does NOT solve the 16K cliff. |
| Track 2B (Split-K + CUDA-Graph + Offload) | **PASS** | ZERO OOMs through 262K on exclusive RTX 3080 Ti (BF16). 1.5B 262K K=4: `triton_sparse_gpu` `0.75 ms` (`13.11×` vs dense, `62.1×` vs eager), `offload_90` `6.98 ms` (`1.40×` vs dense) at `430.9 MiB` (`16.68×` VRAM cut). 3B 262K K=4: `triton_sparse_gpu` `1.01 ms` (`12.54×` vs dense, `98.4×` vs eager), `offload_90` K=16 `13.15 ms` at `557.5 MiB` (`16.57×` VRAM cut). |

### Honest P1/P2 Caveats (from Tier-L Re-verification `01_tierL_wave1_reverify.md`)

1. **`3A P1-1` (rule-aware 1-bit flag predictor)**: On the broader `R2_Gate3_Stress` benchmark, a handcrafted rule-aware streaming predictor using a 1-bit flag can still solve parts of the schedule even after the symmetric `query_scope` fix and over-capacity churn hardening; results therefore demonstrate architectural differential advantage across matched neural arms rather than impossibility of algorithmic shortcuts.
2. **`T2 P1-6` (Qwen2 FP32 phase error)**: Qwen2's own FP32 `cos/sin` computation introduces ~`1.1e-3` phase error relative to FP64 reference at long positions (independent of Track 2's FP64 delta-rotation kernel).
3. **`T2 P1-8` (saved-route writer checkpoint hash provenance)**: Saved-route JSONs verify split/seed/token digests (`prefix_sha256`, `question_sha256`), not the originating writer checkpoint hash; Wave 1 Track 2A evaluates live `oracle_page`, `snapkv`, and `quest_hiertree` directly.
4. **`T1 P2` (`test_protected_files_zero_diff` strictness)**: The test rejects legitimate v4 additions after branch merge; protected-boundary verification uses `git diff --name-only 744ff24 -- <protected_paths>` instead.

