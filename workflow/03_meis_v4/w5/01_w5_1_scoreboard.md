# Wave 5 scoreboard

34 result files · 10,000 bootstrap draws · seed 611 · 95% intervals

Rates are fractions. Differences use the same scale unless labelled pp. Timings are in milliseconds. PENDING marks incomplete or preliminary evidence.

| Track | Panel | Status |
|---|---|---|
| 9A | dev screen | FAIL |
| 9A | placement | PENDING |
| 9A | crossover | PENDING |
| 9A | ku | PENDING |
| 9A | halo | PASS |
| 9A | reader bottleneck | PASS |
| 9A | latency | FAIL |
| 9B | serving | FAIL |
| 9B | intervention | FAIL |
| 9B | shared multiproject | PASS |
| 9C | BRIGHT | PENDING |

## 9A · Sparse retrieval

### Development stop rules · FAIL

| Questions | S6 | S6 pool@64 | S6 hit@16 | Stop sweep | Ranking failure | D1 union | New support (pp) | D1 eligibility |
|---|---|---|---|---|---|---|---|---|
| 200 | FAIL | 0.425 | 0.185 | True | False | 0.85 | 41 | PASS |

| Criterion | Decision |
|---|---|
| S6 pool@64 ≥ 0.60 | FAIL |
| S6 hit@16 ≥ 0.45 | FAIL |
| E2 and no-halo BGE union ≥ 0.75 | PASS |
| New support over E2 ≥ 10 pp | PASS |

### 1.5B placement replication · PENDING

### 3B crossover · PENDING

### KU · PENDING

### Halo falsifier · PASS

| wrong page attribution | cross boundary context |
|---|---|
| False | True |

| length | alignment | halo | shuffled | n | hit | coverage | neighbor only | center score | center score delta | gold rank | best neighbor rank | duplicate adjacent hits | n gold pages |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16384 | centered | 0 | False | 100 | 0.44 | 0.44 | 0.09 | 0.44994 | 0 | 38.37 | 72.75 | 1.91 | 1 |
| 16384 | centered | 0 | True | 100 | 0.24 | 0.24 | 0.05 | 0.41708 | 0 | 71.3 | 82.06 | 1.82 | 1 |
| 16384 | centered | 16 | False | 100 | 0.44 | 0.44 | 0.02 | 0.46383 | 0 | 47.49 | 79.51 | 3.73 | 1 |
| 16384 | centered | 16 | True | 100 | 0.18 | 0.18 | 0.03 | 0.43602 | 0 | 75.47 | 80.36 | 3.67 | 1 |
| 16384 | split | 0 | False | 100 | 0.36 | 0.03 | 0.13 | 0.45011 | 0 | 38.46 | 66.3 | 2.03 | 2 |
| 16384 | split | 0 | True | 100 | 0.18 | 0 | 0.13 | 0.41918 | 0 | 67.69 | 70.98 | 2.08 | 2 |
| 16384 | split | 16 | False | 100 | 0.57 | 0.29 | 0.01 | 0.48253 | 0 | 25.84 | 77.96 | 3.98 | 2 |
| 16384 | split | 16 | True | 100 | 0.26 | 0.06 | 0.02 | 0.45726 | 0 | 46.67 | 81.44 | 4.07 | 2 |
| 65536 | centered | 0 | False | 100 | 0.23 | 0.23 | 0.01 | 0.44994 | 0 | 160.32 | 304.9 | 0.79 | 1 |
| 65536 | centered | 0 | True | 100 | 0.06 | 0.06 | 0.04 | 0.41708 | 0 | 293.96 | 336.66 | 0.81 | 1 |
| 65536 | centered | 16 | False | 100 | 0.27 | 0.27 | 0 | 0.46383 | 0 | 194.38 | 332.39 | 2.19 | 1 |
| 65536 | centered | 16 | True | 100 | 0.09 | 0.09 | 0.01 | 0.43602 | 0 | 311.32 | 334.75 | 2.33 | 1 |
| 65536 | split | 0 | False | 100 | 0.19 | 0 | 0.04 | 0.45011 | 0 | 159.13 | 277.52 | 0.78 | 2 |
| 65536 | split | 0 | True | 100 | 0.06 | 0 | 0.08 | 0.41918 | 0 | 274.76 | 295.16 | 0.8 | 2 |
| 65536 | split | 16 | False | 100 | 0.34 | 0.05 | 0 | 0.48253 | 0 | 105.46 | 324.91 | 2.24 | 2 |
| 65536 | split | 16 | True | 100 | 0.15 | 0 | 0.01 | 0.45726 | 0 | 188.69 | 336.34 | 2.08 | 2 |

| length | alignment | shuffled | delta neighbor only | delta hit | delta full coverage | center miss transfer | center miss to new neighbor only |
|---|---|---|---|---|---|---|---|
| 16384 | centered | False | -0.07 | 0 | 0 | 0 | 0 |
| 16384 | centered | True | -0.02 | -0.06 | -0.06 | 0.02 | 2 |
| 16384 | split | False | -0.12 | 0.21 | 0.26 | 0 | 0 |
| 16384 | split | True | -0.11 | 0.08 | 0.06 | 0.01 | 1 |
| 65536 | centered | False | -0.01 | 0.04 | 0.04 | 0 | 0 |
| 65536 | centered | True | -0.03 | 0.03 | 0.03 | 0 | 0 |
| 65536 | split | False | -0.04 | 0.15 | 0.05 | 0 | 0 |
| 65536 | split | True | -0.07 | 0.09 | 0 | 0 | 0 |

### Reader bottleneck · PASS

A neutral-filler advantage ≥ 5 pp supports presentation interference. Needle-only containment below 0.10 flags reader limitation.

| presentation interference | reader limitation |
|---|---|
| True | False |

| model | arm | metric | stratum | n | natural | replaced miss | forced needle only | forced evidence plus neutral |
|---|---|---|---|---|---|---|---|---|
| /home/erzhu419/models/Qwen2.5-1.5B-Instruct | S6 | contains_ci | all | 100 | 0.01 | 0.14 | 0.55 | 0.5 |
| /home/erzhu419/models/Qwen2.5-1.5B-Instruct | S6 | em_ci | all | 100 | 0.01 | 0.14 | 0.55 | 0.5 |
| /home/erzhu419/models/Qwen2.5-1.5B-Instruct | S6 | contains_ci | complete | 16 | 0.0625 | 0.0625 | 0.5625 | 0.5625 |
| /home/erzhu419/models/Qwen2.5-1.5B-Instruct | S6 | em_ci | complete | 16 | 0.0625 | 0.0625 | 0.5625 | 0.5625 |
| /home/erzhu419/models/Qwen2.5-1.5B-Instruct | S6 | contains_ci | incomplete | 84 | 0 | 0.15476 | 0.54762 | 0.4881 |
| /home/erzhu419/models/Qwen2.5-1.5B-Instruct | S6 | em_ci | incomplete | 84 | 0 | 0.15476 | 0.54762 | 0.4881 |
| /home/erzhu419/models/Qwen2.5-1.5B-Instruct | S6 | contains_ci | common_complete | 9 | 0 | 0 | 0.55556 | 0.44444 |
| /home/erzhu419/models/Qwen2.5-1.5B-Instruct | S6 | em_ci | common_complete | 9 | 0 | 0 | 0.55556 | 0.44444 |
| /home/erzhu419/models/Qwen2.5-1.5B-Instruct | S3 | contains_ci | all | 100 | 0.06 | 0.14 | 0.55 | 0.52 |
| /home/erzhu419/models/Qwen2.5-1.5B-Instruct | S3 | em_ci | all | 100 | 0.06 | 0.14 | 0.55 | 0.52 |
| /home/erzhu419/models/Qwen2.5-1.5B-Instruct | S3 | contains_ci | complete | 27 | 0.22222 | 0.22222 | 0.66667 | 0.66667 |
| /home/erzhu419/models/Qwen2.5-1.5B-Instruct | S3 | em_ci | complete | 27 | 0.22222 | 0.22222 | 0.66667 | 0.66667 |
| /home/erzhu419/models/Qwen2.5-1.5B-Instruct | S3 | contains_ci | incomplete | 73 | 0 | 0.10959 | 0.50685 | 0.46575 |
| /home/erzhu419/models/Qwen2.5-1.5B-Instruct | S3 | em_ci | incomplete | 73 | 0 | 0.10959 | 0.50685 | 0.46575 |
| /home/erzhu419/models/Qwen2.5-1.5B-Instruct | S3 | contains_ci | common_complete | 9 | 0 | 0 | 0.55556 | 0.44444 |
| /home/erzhu419/models/Qwen2.5-1.5B-Instruct | S3 | em_ci | common_complete | 9 | 0 | 0 | 0.55556 | 0.44444 |
| /home/erzhu419/models/Qwen2.5-1.5B-Instruct | D0_halo16 | contains_ci | all | 100 | 0.09 | 0.13 | 0.55 | 0.49 |
| /home/erzhu419/models/Qwen2.5-1.5B-Instruct | D0_halo16 | em_ci | all | 100 | 0.09 | 0.13 | 0.55 | 0.49 |
| /home/erzhu419/models/Qwen2.5-1.5B-Instruct | D0_halo16 | contains_ci | complete | 47 | 0.19149 | 0.19149 | 0.55319 | 0.51064 |
| /home/erzhu419/models/Qwen2.5-1.5B-Instruct | D0_halo16 | em_ci | complete | 47 | 0.19149 | 0.19149 | 0.55319 | 0.51064 |
| /home/erzhu419/models/Qwen2.5-1.5B-Instruct | D0_halo16 | contains_ci | incomplete | 53 | 0 | 0.075472 | 0.54717 | 0.4717 |
| /home/erzhu419/models/Qwen2.5-1.5B-Instruct | D0_halo16 | em_ci | incomplete | 53 | 0 | 0.075472 | 0.54717 | 0.4717 |
| /home/erzhu419/models/Qwen2.5-1.5B-Instruct | D0_halo16 | contains_ci | common_complete | 9 | 0 | 0 | 0.55556 | 0.22222 |
| /home/erzhu419/models/Qwen2.5-1.5B-Instruct | D0_halo16 | em_ci | common_complete | 9 | 0 | 0 | 0.55556 | 0.22222 |
| /home/erzhu419/models/Qwen2.5-3B-Instruct | S6 | contains_ci | all | 100 | 0.04 | 0.21 | 0.43 | 0.34 |
| /home/erzhu419/models/Qwen2.5-3B-Instruct | S6 | em_ci | all | 100 | 0.04 | 0.21 | 0.41 | 0.34 |
| /home/erzhu419/models/Qwen2.5-3B-Instruct | S6 | contains_ci | complete | 16 | 0.25 | 0.25 | 0.4375 | 0.375 |
| /home/erzhu419/models/Qwen2.5-3B-Instruct | S6 | em_ci | complete | 16 | 0.25 | 0.25 | 0.4375 | 0.375 |
| /home/erzhu419/models/Qwen2.5-3B-Instruct | S6 | contains_ci | incomplete | 84 | 0 | 0.20238 | 0.42857 | 0.33333 |
| /home/erzhu419/models/Qwen2.5-3B-Instruct | S6 | em_ci | incomplete | 84 | 0 | 0.20238 | 0.40476 | 0.33333 |
| /home/erzhu419/models/Qwen2.5-3B-Instruct | S6 | contains_ci | common_complete | 9 | 0.11111 | 0.11111 | 0.44444 | 0.33333 |
| /home/erzhu419/models/Qwen2.5-3B-Instruct | S6 | em_ci | common_complete | 9 | 0.11111 | 0.11111 | 0.44444 | 0.33333 |
| /home/erzhu419/models/Qwen2.5-3B-Instruct | S3 | contains_ci | all | 100 | 0.12 | 0.28 | 0.43 | 0.41 |
| /home/erzhu419/models/Qwen2.5-3B-Instruct | S3 | em_ci | all | 100 | 0.12 | 0.28 | 0.41 | 0.41 |
| /home/erzhu419/models/Qwen2.5-3B-Instruct | S3 | contains_ci | complete | 27 | 0.44444 | 0.44444 | 0.55556 | 0.55556 |
| /home/erzhu419/models/Qwen2.5-3B-Instruct | S3 | em_ci | complete | 27 | 0.44444 | 0.44444 | 0.55556 | 0.55556 |
| /home/erzhu419/models/Qwen2.5-3B-Instruct | S3 | contains_ci | incomplete | 73 | 0 | 0.21918 | 0.38356 | 0.35616 |
| /home/erzhu419/models/Qwen2.5-3B-Instruct | S3 | em_ci | incomplete | 73 | 0 | 0.21918 | 0.35616 | 0.35616 |
| /home/erzhu419/models/Qwen2.5-3B-Instruct | S3 | contains_ci | common_complete | 9 | 0.33333 | 0.33333 | 0.44444 | 0.55556 |
| /home/erzhu419/models/Qwen2.5-3B-Instruct | S3 | em_ci | common_complete | 9 | 0.33333 | 0.33333 | 0.44444 | 0.55556 |
| /home/erzhu419/models/Qwen2.5-3B-Instruct | D0_halo16 | contains_ci | all | 100 | 0.14 | 0.21 | 0.43 | 0.35 |
| /home/erzhu419/models/Qwen2.5-3B-Instruct | D0_halo16 | em_ci | all | 100 | 0.14 | 0.21 | 0.41 | 0.35 |
| /home/erzhu419/models/Qwen2.5-3B-Instruct | D0_halo16 | contains_ci | complete | 47 | 0.29787 | 0.29787 | 0.57447 | 0.44681 |
| /home/erzhu419/models/Qwen2.5-3B-Instruct | D0_halo16 | em_ci | complete | 47 | 0.29787 | 0.29787 | 0.57447 | 0.44681 |
| /home/erzhu419/models/Qwen2.5-3B-Instruct | D0_halo16 | contains_ci | incomplete | 53 | 0 | 0.13208 | 0.30189 | 0.26415 |
| /home/erzhu419/models/Qwen2.5-3B-Instruct | D0_halo16 | em_ci | incomplete | 53 | 0 | 0.13208 | 0.26415 | 0.26415 |
| /home/erzhu419/models/Qwen2.5-3B-Instruct | D0_halo16 | contains_ci | common_complete | 9 | 0.11111 | 0.11111 | 0.44444 | 0.22222 |
| /home/erzhu419/models/Qwen2.5-3B-Instruct | D0_halo16 | em_ci | common_complete | 9 | 0.11111 | 0.11111 | 0.44444 | 0.22222 |

| model | arm | neutral minus replaced | isolated minus natural | presentation interference | reader limitation |
|---|---|---|---|---|---|
| /home/erzhu419/models/Qwen2.5-1.5B-Instruct | S6 | 0.36 | 0.54 | True | False |
| /home/erzhu419/models/Qwen2.5-1.5B-Instruct | S3 | 0.38 | 0.49 | True | False |
| /home/erzhu419/models/Qwen2.5-1.5B-Instruct | D0_halo16 | 0.36 | 0.46 | True | False |
| /home/erzhu419/models/Qwen2.5-3B-Instruct | S6 | 0.13 | 0.39 | True | False |
| /home/erzhu419/models/Qwen2.5-3B-Instruct | S3 | 0.13 | 0.31 | True | False |
| /home/erzhu419/models/Qwen2.5-3B-Instruct | D0_halo16 | 0.14 | 0.29 | True | False |

### Sparse 16K batch-one latency · FAIL

| Branch | n | Ingest p50 | Ingest p95 | Route p50 | Route p95 |
|---|---|---|---|---|---|
| all | 200 | 79.96 | 83.941 | 82.114 | 98.901 |
| weak | 197 | 79.978 | 83.948 | 82.133 | 99.19 |
| strong | 3 | 76.847 | 80.37 | 1.2803 | 1.393 |

| Criterion | Decision |
|---|---|
| Median ingest ≤ 160 ms | PASS |
| Median route ≤ 33 ms | FAIL |

## 9B · B3_K1_Gsafe

Exact Clopper–Pearson 95% intervals. Even 64/64 does not prove population 99% accuracy.

Quality requires 100% links, zero route changes, ≥ 99% world exact, ≥ 98% both-world exact and ≤ 1% stale copies. Evicted controls require zero stateless both-world successes and ≤ 5% swapped exact.

Cold p50 must be below 180 ms. At 16K, p95 must be below 220 ms and speedups must reach 3× TTFT and 1.5× for 32 tokens. Longer lengths also require warm p50 below 180 ms.

| Cell | Endpoint | Status | Failed gates | Missing gates |
|---|---|---|---|---|
| 16384_retained | Quality | PASS | — | — |
| 16384_retained | Speed | PASS | — | — |
| 16384_evicted | Quality | PASS | — | — |
| 16384_evicted | Speed | PENDING | — | ttft_speedup_ge_3, cold_32tok_speedup_ge_1p5 |
| 65536_retained | Quality | PASS | — | — |
| 65536_retained | Speed | FAIL | cold_p50_lt_180 | — |
| 65536_evicted | Quality | PASS | — | — |
| 65536_evicted | Speed | FAIL | cold_p50_lt_180 | — |
| 262144_retained | Quality | PASS | — | — |
| 262144_retained | Speed | FAIL | cold_p50_lt_180, cold_floor_lt_180 | — |
| 262144_evicted | Quality | PASS | — | — |
| 262144_evicted | Speed | FAIL | cold_p50_lt_180, cold_floor_lt_180 | — |

| Cell | Metric | k/n | Rate | CI low | CI high |
|---|---|---|---|---|---|
| 16384_retained | world_exact | 256/256 | 1 | 0.98569 | 1 |
| 16384_retained | both_world_exact | 128/128 | 1 | 0.97159 | 1 |
| 16384_retained | stale_rate | 0/256 | 0 | 0 | 0.014306 |
| 16384_retained | linked_payload_hit | 256/256 | 1 | 0.98569 | 1 |
| 16384_evicted | world_exact | 128/128 | 1 | 0.97159 | 1 |
| 16384_evicted | both_world_exact | 64/64 | 1 | 0.94399 | 1 |
| 16384_evicted | stale_rate | 0/128 | 0 | 0 | 0.028408 |
| 16384_evicted | linked_payload_hit | 128/128 | 1 | 0.97159 | 1 |
| 16384_evicted | stateless_both_world | 0/64 | 0 | 0 | 0.056009 |
| 16384_evicted | swapped_live_exact | 0/128 | 0 | 0 | 0.028408 |
| 65536_retained | world_exact | 256/256 | 1 | 0.98569 | 1 |
| 65536_retained | both_world_exact | 128/128 | 1 | 0.97159 | 1 |
| 65536_retained | stale_rate | 0/256 | 0 | 0 | 0.014306 |
| 65536_retained | linked_payload_hit | 256/256 | 1 | 0.98569 | 1 |
| 65536_evicted | world_exact | 128/128 | 1 | 0.97159 | 1 |
| 65536_evicted | both_world_exact | 64/64 | 1 | 0.94399 | 1 |
| 65536_evicted | stale_rate | 0/128 | 0 | 0 | 0.028408 |
| 65536_evicted | linked_payload_hit | 128/128 | 1 | 0.97159 | 1 |
| 65536_evicted | stateless_both_world | 0/64 | 0 | 0 | 0.056009 |
| 65536_evicted | swapped_live_exact | 0/128 | 0 | 0 | 0.028408 |
| 262144_retained | world_exact | 128/128 | 1 | 0.97159 | 1 |
| 262144_retained | both_world_exact | 64/64 | 1 | 0.94399 | 1 |
| 262144_retained | stale_rate | 0/128 | 0 | 0 | 0.028408 |
| 262144_retained | linked_payload_hit | 128/128 | 1 | 0.97159 | 1 |
| 262144_evicted | world_exact | 128/128 | 1 | 0.97159 | 1 |
| 262144_evicted | both_world_exact | 64/64 | 1 | 0.94399 | 1 |
| 262144_evicted | stale_rate | 0/128 | 0 | 0 | 0.028408 |
| 262144_evicted | linked_payload_hit | 128/128 | 1 | 0.97159 | 1 |
| 262144_evicted | stateless_both_world | 0/64 | 0 | 0 | 0.056009 |
| 262144_evicted | swapped_live_exact | 0/128 | 0 | 0 | 0.028408 |

| cell | n requests | cold p50 ms | cold p95 ms | warm p50 ms | pretokenized p50 ms | floor p50 ms | cold 32tok p50 ms | cold_speed_floor_exceeded | ttft speedup | cold 32tok speedup | cold status | warm status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16384_retained | 96 | 112.58 | 162.6 | 76.178 | 82.834 | 37.995 | 843.76 | False | 13.943 | 2.6628 | PASS | — |
| 16384_evicted | 96 | 105.24 | 111.25 | 72.949 | 78.705 | 31.969 | 745.39 | False | — | — | PENDING | — |
| 65536_retained | 96 | 206.02 | 226.14 | 71.68 | 89.368 | 132.25 | 835.09 | False | — | — | FAIL | PASS |
| 65536_evicted | 96 | 202.96 | 229.39 | 71.179 | 88.717 | 130.35 | 822.36 | False | — | — | FAIL | PASS |
| 262144_retained | 96 | 753.42 | 798.12 | 75.859 | 158.95 | 671.81 | 1420.6 | True | — | — | FAIL | PASS |
| 262144_evicted | 96 | 680.98 | 724.36 | 71.955 | 145.42 | 604.15 | 1300.7 | True | — | — | FAIL | PASS |

### Minimal reconstruction

Credit requires a paired both-world gain ≥ 5 pp, a positive CI lower bound and Holm-adjusted two-sided exact McNemar p < 0.05.

**16384 · primary_diagnostic · FAIL**

| Contrast | Pairs | Delta [95% CI] | World delta | b | c | McNemar p | Holm p | Decision |
|---|---|---|---|---|---|---|---|---|
| K1>K2 | 64 | 0 [0, 0] | 0 | 0 | 0 | 1 | 1 | FAIL |
| K2>neutral | 64 | 0 [0, 0] | 0 | 0 | 0 | 1 | 1 | FAIL |
| neutral>competing | 64 | 0.3125 [0.20312, 0.4375] | 0.19531 | 20 | 0 | 1.9073e-06 | 7.6294e-06 | PASS |
| masked>competing | 64 | 0.3125 [0.20312, 0.4375] | 0.19531 | 20 | 0 | 1.9073e-06 | 7.6294e-06 | PASS |

| arm | world | both | designated stale | other displayed code | unseen code | malformed |
|---|---|---|---|---|---|---|
| M1_K1 | 1 | 1 | 0 | 0 | 0 | 0 |
| M2_K2 | 1 | 1 | 0 | 0 | 0 | 0 |
| M3_K16_neutral | 1 | 1 | 0 | 0 | 0 | 0 |
| M4_K16_competing | 0.80469 | 0.6875 | 1 | 24 | 0 | 0 |
| M5_K16_masked_competing | 1 | 1 | 0 | 0 | 0 | 0 |

**262144 · directional_replication · FAIL**

| Contrast | Pairs | Delta [95% CI] | World delta | b | c | McNemar p | Holm p | Decision |
|---|---|---|---|---|---|---|---|---|
| K1>K2 | 64 | 0 [0, 0] | 0 | 0 | 0 | 1 | 1 | FAIL |
| K2>neutral | 64 | 0 [0, 0] | 0 | 0 | 0 | 1 | 1 | FAIL |
| neutral>competing | 64 | 0.078125 [0.015625, 0.15625] | 0.046875 | 5 | 0 | 0.0625 | 0.25 | FAIL |
| masked>competing | 64 | 0.078125 [0.015625, 0.15625] | 0.046875 | 5 | 0 | 0.0625 | 0.25 | FAIL |

| arm | world | both | designated stale | other displayed code | unseen code | malformed |
|---|---|---|---|---|---|---|
| M1_K1 | 1 | 1 | 0 | 0 | 0 | 0 |
| M2_K2 | 1 | 1 | 0 | 0 | 0 | 0 |
| M3_K16_neutral | 1 | 1 | 0 | 0 | 0 | 0 |
| M4_K16_competing | 0.95312 | 0.92188 | 0 | 6 | 0 | 0 |
| M5_K16_masked_competing | 1 | 1 | 0 | 0 | 0 | 0 |

### Shared archives and abstention

The supported panel requires ≥ 98% exact and the negative panel permits zero unauthorized resolutions. Q columns show amortized latency.

| Length | Supported exact | Archive mean [95% CI] | Unauthorized resolves | Q=1 | Q=8 | Q=32 | Decision |
|---|---|---|---|---|---|---|---|
| 65536 | 0.99609 | 0.99609 [0.98828, 1] | 0 | 369.08 | 184.89 | 165.23 | PASS |
| 262144 | 0.99609 | 0.99609 [0.98828, 1] | 0 | 893.52 | 256.35 | 185.58 | PASS |

| Length | Category | Abstentions | Queries |
|---|---|---|---|
| 65536 | role_ambiguity | 32 | 32 |
| 65536 | duplicate_heading | 32 | 32 |
| 65536 | missing | 32 | 32 |
| 65536 | revoked | 32 | 32 |
| 262144 | role_ambiguity | 32 | 32 |
| 262144 | duplicate_heading | 32 | 32 |
| 262144 | missing | 32 | 32 |
| 262144 | revoked | 32 | 32 |

## 9C · BRIGHT retrieval transfer · PENDING
