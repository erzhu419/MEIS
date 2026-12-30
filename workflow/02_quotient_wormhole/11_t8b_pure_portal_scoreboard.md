# MEIS v3 Option-B Scoreboard — Clean `V_AK` Init + Pure Physical Portal (`peer_score_off`)

- **Branch / Code SHA**: `exp/quotient-wormhole` (code SHA `730e5c2688eb26ea25334964cd09107e1ea16fec`, **0 edits** to `hegelkv/` or `remapkv/`)
- **Frozen Mainline**: `meis-v3-hegel-kv @ 6f627e5e5d929f04f8fb7c8fba4fae1c21f7c9ba` (**untouched**, 0 diff on protected paths)
- **External Wrapper (`T8b_entry.py`) SHA256**: `50edfecf3e25cce7d84237f87622dac5905f402c62c052a9c2545c6df528dc81`
- **Completed Jobs**: **10 / 10** (`s301–s305` × 2 arms; `0` failed, `0` cancelled on `jtl110gpu` + `jtl110gpu2`)
- **Design**: Eliminates all three leaks identified in Turn 8 simultaneously — (1) bit-identical `V_AK` init (`fork_rng`), (2) vertical peer-score pooling disabled (`quotient_peer_valid = False`, `ovr == 0.0`), and (3) optional Phase-3 warmup (portals OFF for steps `0..799`, pure physical portals ON for steps `800..1599`).

## 0. Provenance & Invariant Verification

| Arm | Seed | `aligned_initial` vs `R3_V_AK` | `ovr` (4K / 16K) | `mismatch` (4K / 16K) | `no_hop_flips` (4K / 16K) | `A != Q` diffs (4K / 16K) |
|---|---:|---|---:|---:|---:|---:|
| `m4_vak_portal_pure` | `s301` | EXACT vs `R3_V_AK_s301` | `0.0 / 0.0` | `0 / 0` | `0 / 0` | `0 / 0` |
| `m4_vak_portal_pure` | `s302` | EXACT vs `R3_V_AK_s302` | `0.0 / 0.0` | `0 / 0` | `0 / 0` | `0 / 0` |
| `m4_vak_portal_pure` | `s303` | EXACT vs `R3_V_AK_s303` | `0.0 / 0.0` | `0 / 0` | `0 / 0` | `0 / 0` |
| `m4_vak_portal_pure` | `s304` | EXACT vs `R3_V_AK_s304` | `0.0 / 0.0` | `0 / 0` | `0 / 0` | `0 / 0` |
| `m4_vak_portal_pure` | `s305` | EXACT vs `R3_V_AK_s305` | `0.0 / 0.0` | `0 / 0` | `0 / 0` | `0 / 0` |
| `m4_vak_portal_pure_warmup` | `s301` | EXACT vs `R3_V_AK_s301` | `0.0 / 0.0` | `0 / 0` | `0 / 0` | `0 / 0` |
| `m4_vak_portal_pure_warmup` | `s302` | EXACT vs `R3_V_AK_s302` | `0.0 / 0.0` | `0 / 0` | `0 / 0` | `0 / 0` |
| `m4_vak_portal_pure_warmup` | `s303` | EXACT vs `R3_V_AK_s303` | `0.0 / 0.0` | `0 / 0` | `0 / 0` | `0 / 0` |
| `m4_vak_portal_pure_warmup` | `s304` | EXACT vs `R3_V_AK_s304` | `0.0 / 0.0` | `0 / 0` | `0 / 0` | `0 / 0` |
| `m4_vak_portal_pure_warmup` | `s305` | EXACT vs `R3_V_AK_s305` | `0.0 / 0.0` | `0 / 0` | `0 / 0` | `0 / 0` |

## 1. Balanced 5-Seed `R3 compact OOD` Comparison (`s301–s305`, `eval_pairs=128`)

| Arm | 4K Acc | 16K Acc | 16K Branch E | `q_drop` 4K / 16K | Full-128 `b-a` 4K / 16K | Full-128 `b-A` 4K / 16K | `A-Q` 4K / 16K | `Q-V_AK` 4K / 16K | `hop` 16K | `t_cyc` 16K | `j_rt` 16K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `m4_vak_portal_pure` | 96.55±0.98% | 95.64±0.73% | 88.30±2.18% | +1.72±0.35% / +2.34±0.35% | +1.09±0.28% / +1.76±0.35% | +1.72±0.35% / +2.34±0.35% | +0.00±0.00% / +0.00±0.00% | -0.52±0.59% / -0.15±1.16% | 0.061±0.015 | 188±47 | 24±0 |
| `m4_vak_portal_pure_warmup` | 96.96±0.59% | 95.81±0.71% | 89.43±1.61% | +1.41±0.08% / +2.25±0.22% | +1.07±0.07% / +1.88±0.38% | +1.41±0.08% / +2.25±0.22% | +0.00±0.00% / +0.00±0.00% | +0.20±0.93% / +0.10±1.02% | 0.063±0.011 | 195±37 | 24±0 |
| `m4_vanilla_aligned_AK` | 95.35±1.31% | 93.46±0.34% | 82.83±1.86% | — / — | — / — | — / — | — / — | — / — | 0.000±0.000 | 0±0 | 20±0 |
| `m4_quotient_portal` | 96.45±0.58% | 92.86±1.20% | 82.77±2.81% | +1.93±1.02% / +1.70±0.73% | +1.57±0.39% / +3.24±0.97% | +1.62±0.36% / +3.53±1.00% | +0.31±0.91% / -1.83±1.42% | -0.83±1.20% / -2.30±0.91% | 0.082±0.010 | 254±32 | 22±1 |
| `m4_quotient_portal_OFF` | 95.10±1.18% | 92.38±1.09% | 80.00±3.02% | — / — | — / — | — / — | — / — | — / — | 0.000±0.000 | 0±0 | 20±0 |
| `m4_quotient_portal_sham` | 95.20±1.08% | 91.40±0.68% | 77.73±2.42% | -0.20±0.33% / -0.27±0.29% | — / — | — / — | — / — | — / — | 0.000±0.000 | 0±0 | 27±1 |
| `FROZEN m4_vanilla` | 91.04±2.26% | 87.88±1.90% | 68.50±5.19% | — / — | — / — | — / — | — / — | — / — | 0.000±0.000 | 0±0 | 20±0 |
| `FROZEN m4_hegel` | 77.86±1.54% | 76.91±3.37% | 39.34±7.95% | — / — | — / — | — / — | — / — | — / — | 0.404±0.349 | 1242±1073 | 28±0 |
| `FROZEN b0_flat` | 93.93±1.12% | 93.96±1.13% | 82.54±3.30% | — / — | — / — | — / — | — / — | — / — | 0.000±0.000 | 0±0 | 1019±0 |
| `FROZEN b1_symtree` | 72.32±4.52% | 72.36±4.24% | 29.16±9.59% | — / — | — / — | — / — | — / — | — / — | 0.000±0.000 | 0±0 | 16±0 |

## 2. Per-Seed Raw Matrix & Paired Contrasts (`s301–s305`)

### 2A. Per-Seed Accuracies (`3,072` queries per seed)

| Seed | 4K `pure` | 4K `warm` | 4K `V_AK` | 4K `flat` | 16K `pure` | 16K `warm` | 16K `V_AK` | 16K `old_P` | 16K `flat` | 16K `pure-V_AK` | 16K `warm-V_AK` | 16K `pure-flat` | 16K `warm-flat` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s301` | 96.58% | 96.45% | 95.90% | 94.37% | 95.74% | 96.09% | 93.10% | 94.37% | 94.43% | +2.64 pp | +2.99 pp | +1.30 pp | +1.66 pp |
| `s302` | 98.18% | 97.66% | 97.07% | 92.06% | 96.00% | 96.65% | 93.59% | 92.48% | 92.06% | +2.41 pp | +3.06 pp | +3.94 pp | +4.59 pp |
| `s303` | 95.70% | 96.29% | 93.49% | 93.75% | 96.42% | 95.96% | 93.13% | 93.65% | 93.82% | +3.29 pp | +2.83 pp | +2.60 pp | +2.15 pp |
| `s304` | 95.87% | 97.40% | 95.28% | 94.73% | 94.47% | 94.73% | 93.55% | 91.24% | 94.73% | +0.91 pp | +1.17 pp | -0.26 pp | +0.00 pp |
| `s305` | 96.42% | 97.01% | 95.02% | 94.76% | 95.61% | 95.61% | 93.91% | 92.55% | 94.76% | +1.69 pp | +1.69 pp | +0.85 pp | +0.85 pp |

### 2B. Paired 5-Seed Contrasts

| Contrast | Per-Seed Integer Δ | Mean ± Sample SD | Range (pp) | LOFO Mean Range (pp) | Pos |
|---|---|---:|---:|---:|---:|
| **16K `pure - V_AK`** | `[81, 74, 101, 28, 52]` / 3072 | +2.188 ± 0.913 pp | [+0.91, +3.29] | [+1.91, +2.51] | 5/5 |
| 4K `pure - V_AK` | `[21, 34, 68, 18, 43]` / 3072 | +1.198 ± 0.656 pp | [+0.59, +2.21] | [+0.94, +1.35] | 5/5 |
| 16K Branch E `pure - V_AK` | `[67, 54, 83, 34, 42]` / 1024 | +5.469 ± 1.912 pp | [+3.32, +8.11] | [+4.81, +6.01] | 5/5 |
| **16K `pure - old_P`** | `[42, 108, 85, 99, 94]` / 3072 | +2.786 ± 0.838 pp | [+1.37, +3.52] | [+2.60, +3.14] | 5/5 |
| 4K `pure - old_P` | `[-10, 61, -45, 4, 5]` / 3072 | +0.098 ± 1.244 pp | [-1.46, +1.99] | [-0.37, +0.49] | 3/5 |
| 16K `pure - OFF` | `[101, 141, 71, 62, 127]` / 3072 | +3.268 ± 1.115 pp | [+2.02, +4.59] | [+2.94, +3.58] | 5/5 |
| **16K `pure - b0_flat`** | `[40, 121, 80, -8, 26]` / 3072 | +1.686 ± 1.625 pp | [-0.26, +3.94] | [+1.12, +2.17] | 4/5 |
| 4K `pure - b0_flat` | `[68, 188, 60, 35, 51]` / 3072 | +2.617 ± 1.998 pp | [+1.14, +6.12] | [+1.74, +2.99] | 5/5 |
| 16K Branch E `pure - b0_flat` | `[36, 147, 72, 12, 28]` / 1024 | +5.762 ± 5.262 pp | [+1.17, +14.36] | [+3.61, +6.91] | 5/5 |
| **16K `warm - V_AK`** | `[92, 94, 87, 36, 52]` / 3072 | +2.350 ± 0.862 pp | [+1.17, +3.06] | [+2.17, +2.64] | 5/5 |
| 4K `warm - V_AK` | `[17, 18, 86, 65, 61]` / 3072 | +1.608 ± 0.997 pp | [+0.55, +2.80] | [+1.31, +1.87] | 5/5 |
| 16K Branch E `warm - V_AK` | `[76, 59, 75, 80, 48]` / 1024 | +6.602 ± 1.326 pp | [+4.69, +7.81] | [+6.30, +7.08] | 5/5 |
| **16K `warm - old_P`** | `[53, 128, 71, 107, 94]` / 3072 | +2.949 ± 0.960 pp | [+1.73, +4.17] | [+2.64, +3.26] | 5/5 |
| 4K `warm - old_P` | `[-14, 45, -27, 51, 23]` / 3072 | +0.508 ± 1.135 pp | [-0.88, +1.66] | [+0.22, +0.85] | 3/5 |
| 16K `warm - OFF` | `[112, 161, 57, 70, 127]` / 3072 | +3.431 ± 1.381 pp | [+1.86, +5.24] | [+2.98, +3.82] | 5/5 |
| **16K `warm - b0_flat`** | `[51, 141, 66, 0, 26]` / 3072 | +1.849 ± 1.736 pp | [+0.00, +4.59] | [+1.16, +2.31] | 4/5 |
| 4K `warm - b0_flat` | `[64, 172, 78, 82, 69]` / 3072 | +3.027 ± 1.456 pp | [+2.08, +5.60] | [+2.38, +3.26] | 5/5 |
| 16K Branch E `warm - b0_flat` | `[45, 152, 64, 58, 34]` / 1024 | +6.895 ± 4.587 pp | [+3.32, +14.84] | [+4.91, +7.79] | 5/5 |

## 3. Exact 16K Ordered Decomposition & `B/E` vs `D/F` Breakdown

| Arm | `P - V_AK` | `P - A` (phys edges) | `A - Q` (peer/diff) | `Q - V_AK` (backbone) | Max Closure Err |
|---|---:|---:|---:|---:|---:|
| `m4_vak_portal_pure` | +2.19±0.91% | +2.34±0.35% | +0.00±0.00% | -0.15±1.16% | `7.29e-17` |
| `m4_vak_portal_pure_warmup` | +2.35±0.86% | +2.25±0.22% | +0.00±0.00% | +0.10±1.02% | `7.29e-17` |
| `m4_quotient_portal` | -0.60±1.46% | +3.53±1.00% | -1.83±1.42% | -2.30±0.91% | `7.63e-17` |

### Pooled 16K `0–128` Branch Breakdown (5 Seeds)

| Arm | Branch | `n` | `hops` | `before-after` (net / pp) | `after` H/R/W2W | `before-all_off` (net / pp) | `all_off` H/R/W2W | `A-Q` (net / pp) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `m4_vak_portal_pure` | `BE` | 10240 | 546 | +270 (+2.64 pp) | 276/6/8 | +359 (+3.51 pp) | 365/6/8 | +0 (+0.00 pp) |
| `m4_vak_portal_pure` | `DF` | 5120 | 378 | +0 (+0.00 pp) | 0/0/0 | +0 (+0.00 pp) | 0/0/0 | +0 (+0.00 pp) |
| `m4_vak_portal_pure` | `E` | 5120 | 414 | +248 (+4.84 pp) | 254/6/8 | +327 (+6.39 pp) | 333/6/8 | +0 (+0.00 pp) |
| `m4_vak_portal_pure_warmup` | `BE` | 10240 | 534 | +286 (+2.79 pp) | 292/6/6 | +342 (+3.34 pp) | 348/6/6 | +0 (+0.00 pp) |
| `m4_vak_portal_pure_warmup` | `DF` | 5120 | 420 | +2 (+0.04 pp) | 2/0/0 | +4 (+0.08 pp) | 4/0/0 | +0 (+0.00 pp) |
| `m4_vak_portal_pure_warmup` | `E` | 5120 | 408 | +284 (+5.55 pp) | 290/6/6 | +338 (+6.60 pp) | 344/6/6 | +0 (+0.00 pp) |
| `m4_quotient_portal` | `BE` | 10240 | 700 | +496 (+4.84 pp) | 504/8/4 | +540 (+5.27 pp) | 542/2/4 | -219 (-2.14 pp) |
| `m4_quotient_portal` | `DF` | 5120 | 556 | +2 (+0.04 pp) | 2/0/4 | +2 (+0.04 pp) | 2/0/4 | -62 (-1.21 pp) |
| `m4_quotient_portal` | `E` | 5120 | 592 | +455 (+8.89 pp) | 463/8/4 | +489 (+9.55 pp) | 491/2/4 | -163 (-3.18 pp) |

## 4. `D/F` Physical-Edge Flip Summary (All 10 Jobs × 2 Lengths)

Total `D/F` flips (`before != after`) across both Option-B arms (`20,480` `D/F` query observations): **`2`**. Breakdown by `(arm, class)`: **`{('m4_vak_portal_pure_warmup', 'helped'): 2}`**.

| Arm | Seed | Length | Scene | World | Probe | Branch | Truth | `before` | `after` | `all_off` | `q_off` | `first_edge` | Class |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| `m4_vak_portal_pure_warmup` | `s301` | 16384 | 4 | 0 | 9 | `F` | 31 | 31 | 32 | 32 | 32 | 2063 | `helped` |
| `m4_vak_portal_pure_warmup` | `s301` | 16384 | 4 | 1 | 9 | `F` | 31 | 31 | 32 | 32 | 32 | 2063 | `helped` |

