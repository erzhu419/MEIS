# Wave 5 scoreboard

43 result files · 10,000 bootstrap draws · seed 611 · 95% intervals

Rates are fractions. Differences use the same scale unless labelled pp. Timings are in milliseconds. PENDING marks incomplete or preliminary evidence.

| Track | Panel | Status |
|---|---|---|
| 9A | dev screen | FAIL |
| 9A | placement | FAIL |
| 9A | crossover | PASS |
| 9A | ku | FAIL |
| 9A | halo | PASS |
| 9A | reader bottleneck | PASS |
| 9A | latency | FAIL |
| 9B | serving | FAIL |
| 9B | intervention | FAIL |
| 9B | shared multiproject | PASS |
| 9C | BRIGHT | FAIL |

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

### 1.5B placement replication · FAIL

| arm | n | hit@64 | hit@16 | full needle coverage@16 | contains ci |
|---|---|---|---|---|---|
| legacy_snapkv | 200 | 0.98 | 0.69 | 0.58 | 0.08 |
| legacy_quest_hiertree | 200 | 0.9 | 0.65 | 0.565 | 0.14 |
| S0 | 200 | 0.355 | 0.085 | 0.045 | 0.01 |
| S2 | 200 | 0.21 | 0.02 | 0.01 | 0 |
| S3 | 200 | 0.605 | 0.415 | 0.36 | 0.12 |
| S5 | 200 | 0.505 | 0.315 | 0.285 | 0.05 |
| S6 | 200 | 0.525 | 0.225 | 0.165 | 0.04 |
| S8 | 200 | 0.44 | 0.08 | 0.07 | 0.015 |
| D0_halo16 | 200 | 0.82 | 0.51 | 0.45 | 0.08 |
| D0_nohalo | 200 | 0.82 | 0.485 | 0.45 | 0.1 |
| D0_halo16_shuf | 200 | 0.61 | 0.265 | 0.21 | 0.045 |
| D0_nohalo_shuf | 200 | 0.56 | 0.3 | 0.265 | 0.065 |
| D1 | 200 | 0.78 | 0.39 | 0.35 | 0.045 |

| hit@64 | hit@16 | full needle coverage@16 | contains ci |
|---|---|---|---|
| 105 | 45 | 33 | 8 |

| graduation | s6 minus s8 | s6 minus s3 | positive families |
|---|---|---|---|
| FAIL | 0.145 | -0.19 | 1 |

| contrast | hit@64 | hit@16 | contains ci |
|---|---|---|---|
| S6 − S5 | 0.02 | -0.09 | -0.01 |

| Base family | n | S6 − S3 hit@16 |
|---|---|---|
| 0409 | 40 | 0 |
| 0401 | 40 | -0.275 |
| 0405 | 40 | 0.05 |
| 0408 | 40 | -0.175 |
| 0402 | 40 | -0.55 |

| Criterion | Decision |
|---|---|
| S6 hit@64 ≥ 150/200 | FAIL |
| S6 hit@16 ≥ 120/200 | FAIL |
| Full coverage ≥ 100/200 | FAIL |
| Answer containment ≥ 20/200 | FAIL |
| Hit advantage over S8 ≥ 10 pp | PASS |
| Hit advantage over S3 ≥ 5 pp | FAIL |
| Positive lift in ≥ 4/5 families | FAIL |
| S6 over S5 gains ≥ 5 pp in pool or hit and loses ≤ 1 pp in answers | FAIL |

S6 − SnapKV is descriptive. The family bootstrap has only five groups.

| Metric | Resampling | Units | Delta [95% CI] |
|---|---|---|---|
| hit@16 | paired_ci | 200 | -0.465 [-0.555, -0.375] |
| hit@16 | family_ci | 5 | -0.465 [-0.725, -0.12] |
| hit@16 | book_ci | 5 | -0.465 [-0.605, -0.325] |
| hit@16 | Omit 0409 | 4 | -0.475 [-0.7875, -0.0125] |
| hit@16 | Omit 0401 | 4 | -0.41875 [-0.74375, 0] |
| hit@16 | Omit 0408 | 4 | -0.43125 [-0.75, -0.0125] |
| hit@16 | Omit 0402 | 4 | -0.36875 [-0.625, 0] |
| hit@16 | Omit 0405 | 4 | -0.63125 [-0.7875, -0.48125] |
| contains_ci | paired_ci | 200 | -0.04 [-0.09, 0.01] |
| contains_ci | family_ci | 5 | -0.04 [-0.14, 0.08] |
| contains_ci | book_ci | 5 | -0.04 [-0.105, 0.025] |
| contains_ci | Omit 0409 | 4 | -0.025 [-0.15625, 0.11875] |
| contains_ci | Omit 0401 | 4 | -0.0375 [-0.15625, 0.10625] |
| contains_ci | Omit 0408 | 4 | -0.04375 [-0.1625, 0.10625] |
| contains_ci | Omit 0402 | 4 | 0 [-0.08125, 0.11875] |
| contains_ci | Omit 0405 | 4 | -0.09375 [-0.1625, -0.0375] |

### 3B crossover · PASS

| arm | n | hit@64 | hit@16 | full needle coverage@16 | contains ci |
|---|---|---|---|---|---|
| S3 | 100 | 0.51 | 0.35 | 0.31 | 0.12 |
| S6 | 100 | 0.55 | 0.21 | 0.21 | 0.01 |
| D0_halo16 | 100 | 0.79 | 0.55 | 0.46 | 0.1 |
| D1 | 100 | 0.75 | 0.41 | 0.39 | 0.08 |
| legacy_snapkv | 100 | 0.88 | 0.64 | 0.61 | 0.2 |

| matched 1p5b | s6 minus s3 |
|---|---|
| True | -0.14 |

| matched 1p5b arm | hit@64 | hit@16 | full needle coverage@16 | contains ci |
|---|---|---|---|---|
| legacy_snapkv | 0.98 | 0.7 | 0.59 | 0.09 |
| S3 | 0.63 | 0.42 | 0.38 | 0.15 |
| S6 | 0.49 | 0.21 | 0.15 | 0.05 |
| D0_halo16 | 0.79 | 0.55 | 0.46 | 0.11 |
| D1 | 0.77 | 0.34 | 0.32 | 0.08 |

S6 − SnapKV is descriptive. The family bootstrap has only five groups.

| Metric | Resampling | Units | Delta [95% CI] |
|---|---|---|---|
| hit@16 | paired_ci | 100 | -0.43 [-0.56, -0.3] |
| hit@16 | family_ci | 5 | -0.43 [-0.74, 0.01] |
| hit@16 | book_ci | 5 | -0.43 [-0.63, -0.25] |
| hit@16 | Omit 0409 | 4 | -0.3625 [-0.7875, 0.175] |
| hit@16 | Omit 0401 | 4 | -0.425 [-0.8, 0.125] |
| hit@16 | Omit 0408 | 4 | -0.4125 [-0.8, 0.125] |
| hit@16 | Omit 0402 | 4 | -0.3125 [-0.6375, 0.175] |
| hit@16 | Omit 0405 | 4 | -0.6375 [-0.8, -0.475] |
| contains_ci | paired_ci | 100 | -0.19 [-0.27, -0.11] |
| contains_ci | family_ci | 5 | -0.19 [-0.38, 0] |
| contains_ci | book_ci | 5 | -0.19 [-0.3, -0.11] |
| contains_ci | Omit 0409 | 4 | -0.1375 [-0.375, 0.025] |
| contains_ci | Omit 0401 | 4 | -0.2375 [-0.45, -0.025] |
| contains_ci | Omit 0408 | 4 | -0.2125 [-0.45, 0.025] |
| contains_ci | Omit 0402 | 4 | -0.1125 [-0.3, 0.025] |
| contains_ci | Omit 0405 | 4 | -0.25 [-0.45, -0.05] |

### KU · FAIL

| policy | arm | ans substr | token f1 | ans substr num | latest rec | all evid rec |
|---|---|---|---|---|---|---|
| newest_16k | S0 | 0.28205 | 0.15019 | 0.29487 | 0.38462 | 0.2894 |
| newest_16k | S1 | 0.30769 | 0.15668 | 0.33333 | 0.39744 | 0.29292 |
| newest_16k | S2 | 0.32051 | 0.15751 | 0.33333 | 0.39744 | 0.29933 |
| newest_16k | S3 | 0.30769 | 0.15284 | 0.33333 | 0.39744 | 0.28896 |
| newest_16k | S6 | 0.26923 | 0.15976 | 0.30769 | 0.38462 | 0.28651 |
| newest_64k | S0 | 0.38462 | 0.16712 | 0.42308 | 0.70513 | 0.38347 |
| newest_64k | S1 | 0.52564 | 0.19648 | 0.60256 | 0.92308 | 0.55523 |
| newest_64k | S2 | 0.55128 | 0.20539 | 0.57692 | 0.91026 | 0.5334 |
| newest_64k | S3 | 0.55128 | 0.21945 | 0.60256 | 0.9359 | 0.56135 |
| newest_64k | S6 | 0.51282 | 0.20448 | 0.53846 | 0.83333 | 0.49078 |
| full | S0 | 0.30769 | 0.1503 | 0.35897 | 0.61538 | 0.33725 |
| full | S1 | 0.44872 | 0.18445 | 0.48718 | 0.9359 | 0.57924 |
| full | S2 | 0.46154 | 0.1911 | 0.48718 | 0.92308 | 0.56746 |
| full | S3 | 0.4359 | 0.17607 | 0.47436 | 0.89744 | 0.5514 |
| full | S6 | 0.42308 | 0.18513 | 0.44872 | 0.83333 | 0.53066 |
| fixed_pack | S0 | 0.53846 | 0.21982 | 0.58974 | 0.88462 | 0.54574 |
| fixed_pack | S1 | 0.48718 | 0.19587 | 0.5 | 0.94872 | 0.5983 |
| fixed_pack | S2 | 0.53846 | 0.19556 | 0.53846 | 0.97436 | 0.61022 |
| fixed_pack | S3 | 0.52564 | 0.19654 | 0.53846 | 0.94872 | 0.59578 |
| fixed_pack | S6 | 0.5 | 0.19128 | 0.51282 | 0.88462 | 0.58431 |

| policy | n | net vs s0 | net vs s2 | delta f1 | hard cap | p50 | p95 | partial | absent | complete |
|---|---|---|---|---|---|---|---|---|---|---|
| newest_16k | 78 | -1 | -4 | 0.0095746 | 16256 | 16154 | 16250 | 30 | 47 | 1 |
| newest_64k | 78 | 10 | -3 | 0.037353 | 65408 | 65226 | 65384 | 51 | 5 | 22 |
| full | 78 | 9 | -3 | 0.03483 | — | 1.0616e+05 | 1.0806e+05 | — | — | 78 |
| fixed_pack | 78 | -3 | -3 | -0.028544 | 16384 | 16256 | 16256 | — | — | 78 |

| Target policies | Within-question delta [95% CI] | Default deployment blocked |
|---|---|---|
| FAIL | 0.076923 [0.034188, 0.12393] | True |

| Criterion | Decision |
|---|---|
| newest_16k net gain over S0 ≥ 1 | FAIL |
| newest_16k net change against S2 ≥ −2 | FAIL |
| newest_16k F1 change against S0 ≥ −0.01 | PASS |
| newest_64k net gain over S0 ≥ 1 | PASS |
| newest_64k net change against S2 ≥ −2 | FAIL |
| newest_64k F1 change against S0 ≥ −0.01 | PASS |
| full net gain over S0 ≥ 1 | PASS |
| full net change against S2 ≥ −2 | FAIL |
| full F1 change against S0 ≥ −0.01 | PASS |
| Fixed pack gains ≥ 1 question against S0 | FAIL |
| fixed_pack net change against S2 ≥ −2 | FAIL |
| fixed_pack F1 change against S0 ≥ −0.01 | FAIL |
| Target-policy average CI lower bound > 0 | PASS |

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
| all | 200 | 71.839 | 80.079 | 80.225 | 93.608 |
| weak | 198 | 71.839 | 80.103 | 80.382 | 93.671 |
| strong | 2 | 61.028 | 71.869 | 1.4561 | 1.4656 |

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

## 9C · BRIGHT retrieval transfer · FAIL

Only doc_bm25 scores whole documents. S2, S3, S6 and S8 use the best page per document.
Intervals resample questions within each fixed domain. Domains have equal macro weight.

| Arm | Macro nDCG@10 | Macro Hit@16 |
|---|---|---|
| doc_bm25 | 0.10484 | 0.34991 |
| S2 | 0.10063 | 0.35459 |
| S3 | 0.11345 | 0.3783 |
| S6 | 0.097332 | 0.34206 |
| S8 | 0.094926 | 0.32835 |

| Contrast | Macro delta [95% CI] | Positive domains |
|---|---|---|
| S6 - S2 | -0.0032953 [-0.0066796, -0.00014925] | 0/7 |
| S6 - S3 | -0.016122 [-0.02863, -0.0035868] | 0/7 |
| S6 - doc_bm25 | -0.0075056 [-0.018343, 0.0029522] | 1/7 |
| S6 - S8 | 0.0024061 [0.00076172, 0.0045324] | 6/7 |

| Criterion | Decision |
|---|---|
| S6 − S2 macro nDCG@10 ≥ 0.02 | FAIL |
| S6 − S2 CI lower bound > 0 | FAIL |
| Positive S6 − S2 in ≥ 5/7 domains | FAIL |
| S6 − S3 ≥ −0.01 | FAIL |
| S6 − doc_bm25 ≥ −0.01 | PASS |

| Domain | Arm | n | nDCG@10 | Hit@16 | Low overlap n | Low overlap nDCG@10 | Low overlap Hit@16 |
|---|---|---|---|---|---|---|---|
| biology | doc_bm25 | 103 | 0.097624 | 0.33981 | 26 | 0.059134 | 0.11538 |
| biology | S2 | 103 | 0.10417 | 0.42718 | 26 | 0.032204 | 0.11538 |
| biology | S3 | 103 | 0.13068 | 0.46602 | 26 | 0.060848 | 0.19231 |
| biology | S6 | 103 | 0.096127 | 0.40777 | 26 | 0.032204 | 0.11538 |
| biology | S8 | 103 | 0.095484 | 0.39806 | 26 | 0.032204 | 0.11538 |
| earth_science | doc_bm25 | 116 | 0.1313 | 0.46552 | 29 | 0.08359 | 0.24138 |
| earth_science | S2 | 116 | 0.23053 | 0.62069 | 29 | 0.14578 | 0.31034 |
| earth_science | S3 | 116 | 0.23526 | 0.68103 | 29 | 0.16669 | 0.51724 |
| earth_science | S6 | 116 | 0.23053 | 0.62069 | 29 | 0.14578 | 0.31034 |
| earth_science | S8 | 116 | 0.23053 | 0.62069 | 29 | 0.14578 | 0.31034 |
| economics | doc_bm25 | 103 | 0.087487 | 0.26214 | 26 | 0 | 0 |
| economics | S2 | 103 | 0.076275 | 0.26214 | 26 | 0 | 0 |
| economics | S3 | 103 | 0.072666 | 0.26214 | 26 | 0 | 0.038462 |
| economics | S6 | 103 | 0.072432 | 0.24272 | 26 | 0.016564 | 0.038462 |
| economics | S8 | 103 | 0.068251 | 0.23301 | 26 | 0 | 0 |
| psychology | doc_bm25 | 101 | 0.067158 | 0.28713 | 26 | 0 | 0.038462 |
| psychology | S2 | 101 | 0.057485 | 0.28713 | 26 | 0 | 0.038462 |
| psychology | S3 | 101 | 0.079638 | 0.30693 | 26 | 0 | 0 |
| psychology | S6 | 101 | 0.053312 | 0.25743 | 26 | 0 | 0.038462 |
| psychology | S8 | 101 | 0.045361 | 0.21782 | 26 | 0 | 0.038462 |
| robotics | doc_bm25 | 101 | 0.11022 | 0.29703 | 26 | 0.016564 | 0.038462 |
| robotics | S2 | 101 | 0.070931 | 0.24752 | 26 | 0.016564 | 0.038462 |
| robotics | S3 | 101 | 0.093433 | 0.24752 | 26 | 0.05334 | 0.076923 |
| robotics | S6 | 101 | 0.06751 | 0.23762 | 26 | 0.016564 | 0.038462 |
| robotics | S8 | 101 | 0.066667 | 0.22772 | 26 | 0.016564 | 0.038462 |
| stackoverflow | doc_bm25 | 117 | 0.14996 | 0.42735 | 30 | 0.033333 | 0.066667 |
| stackoverflow | S2 | 117 | 0.089886 | 0.35043 | 30 | 0.064 | 0.13333 |
| stackoverflow | S3 | 117 | 0.092701 | 0.34188 | 30 | 0 | 0 |
| stackoverflow | S6 | 117 | 0.089192 | 0.35043 | 30 | 0.064 | 0.13333 |
| stackoverflow | S8 | 117 | 0.088005 | 0.34188 | 30 | 0.064 | 0.13333 |
| sustainable_living | doc_bm25 | 108 | 0.090113 | 0.37037 | 27 | 0.048186 | 0.14815 |
| sustainable_living | S2 | 108 | 0.075106 | 0.28704 | 27 | 0.023368 | 0.037037 |
| sustainable_living | S3 | 108 | 0.08979 | 0.34259 | 27 | 0.037696 | 0.074074 |
| sustainable_living | S6 | 108 | 0.072216 | 0.27778 | 27 | 0.023368 | 0.037037 |
| sustainable_living | S8 | 108 | 0.070178 | 0.25926 | 27 | 0.023368 | 0.037037 |
