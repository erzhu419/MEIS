# MEIS v5 Week-1b — Charged 96-Update Canary Repricing Ledger

- **Decision**: **`GO_RESUME_96_TO_512`** (`H_forecast_exact = 0.7364 GPU-h <= 3.0000 GPU-h`, `4.1×` headroom)
- **Code Commit**: `f719ec3` (`origin/meis-v5-hegel-attention`, Tier-L Pass 1 `PASS_P0_ZERO`, `87/87` pytest on `jtl311linux`)
- **Hardware**: `jtl110gpu` (`2 × RTX 3080 Ti 12 GB`, `node007` excluded, `jtl110gpu2` untouched)
- **Canary Jobs**: `t246353` (`c4_rtr`), `t246354` (`direct_ptr`), `t246355` (`full_causal`) — **`3 done, 0 failed, 0 cancelled`** in `6m 47s` wall clock.

## 1. Per-Arm Canary Measurements (`u=96/512`, `dev=128f` @ `u=64`)

| Arm | `t_75` (s/u) | `H_spent` (h) | `eval64` (s) | `arm_H_fc` (h) | Peak VRAM | GPU UUID / Temp | `u=96` Losses (`text / ans / route / valid`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `c4_rtr` | **2.1157** | 0.0663 | 59.6 | 0.3108 | 5,491 MiB (5.36 GiB) | `GPU-35e219d6` / 58°C | `7.469 / 2.545 / 0.475 / 0.011` |
| `direct_ptr` | **1.5540** | 0.0521 | 46.9 | 0.2317 | 5,580 MiB (5.45 GiB) | `GPU-b81f7046` / 66°C | `7.472 / 2.600 / 1.136 / 0.031` |
| `full_causal` | **0.6698** | 0.0214 | 7.6 | 0.0988 | 4,717 MiB (4.61 GiB) | `GPU-35e219d6` / 61°C | `7.457 / 5.401 / 0.000 / 0.000` |

## 2. Combined Three-Arm Forecast (Turn-2 Formula)

- `H_spent_total` = `0.0663 + 0.0521 + 0.0214` = **`0.1399 GPU-h`**
- `rem_train_h` = `416 × (2.1157 + 1.5540 + 0.6698) / 3600` = **`0.5015 GPU-h`**
- `rem_eval_h` = `3 × (59.6 + 46.9 + 7.6) / 3600` = **`0.0951 GPU-h`**
- **`H_forecast_exact`** = **`0.7364 GPU-h`** (cap `<= 3.0000 GPU-h`; conservative flat-`0.75h`-overhead bound = `1.3913 GPU-h`).
- All 3 arms run far below the `5.273 s/u` budget limit (`L1-04` routing sync optimization deferred).

## 3. Early Signal Snapshot (`dev@64`, `128` families, `dev_seed=202702`)

| Arm | `G0` / `G1` | `F2_orc M6` | `F1 iso / nb_iso` | `F3 typed` (`joint / bal / sup / unsup / alias`) | `F3 learned` (`bal / surv / rest`) | Gates `TRUE` @ `u=64` |
| --- | :---: | ---: | ---: | --- | --- | --- |
| `c4_rtr` | PASS / PASS | **100.0%** | **15.6% / 10.9%** | **51.6% / 90.0%** / 80.0% / 100.0% / 88.7% | 43.9% / 80.9% / 80.9% | **`P5`, `P7`** |
| `direct_ptr` | PASS / PASS | **100.0%** | 9.4% / 9.4% | 11.7% / 79.2% / 58.4% / 100.0% / 64.8% | 64.0% / 54.3% / 39.8% | `P7` |
| `full_causal` | PASS / PASS | 71.9% | 5.5% / 5.5% | 0.0% / 50.4% / 0.7% / 100.0% / 50.0% | 50.4% / 0.0% / 0.0% | `P7` |

Action: Resume all 3 arms cleanly from `/home/erzhu419/mine_code/MEIS_v5/ckpts_w1b/{arm}_s501/{arm}_s501.opt.pt` (`step=96 -> 512`).
