# MEIS v5 Week-1b-v2 — Charged 96-Update Canary Repricing Ledger

- **Decision**: **`GO_RESUME_ALL_3_ARMS`** (`S_forecast_all3 = 3,237.81 GPU-s = 0.8994 GPU-h <= 3,600.0 GPU-s`, `362.19 GPU-s` headroom)
- **Code Commit**: `7c7e43aa58a45b119db84d940e439bf4fb7e97d4` (`origin/meis-v5-hegel-attention`, Tier-L Pass 1 `PASS_P0_ZERO`, `97/97` pytest on `jtl311linux`)
- **Hardware**: `jtl110gpu` (`2 × RTX 3080 Ti 12 GB`, `node007` excluded, `jtl110gpu2` untouched)
- **Canary Jobs**: `t246364` (`c4_rtr`), `t246365` (`direct_ptr`), `t246366` (`full_causal`) — **`3 done, 0 failed, 0 cancelled`** in `5m 55s` wall clock.

## 1. Per-Arm Canary Measurements (`u=96`, `dev=128f` @ `u=64`)

| Arm | `lr_total` | `r` (rem evals) | Internal `spent` (s) | Scheduler `wall` (s) | `t_75` (s/u) | `E_64` (s) | `rem` (s) | Peak VRAM | GPU UUID / Temp | `u=96` Losses (`text/ans/route/valid`) | `dir_grad_norm / tau` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| `c4_rtr` | 512 | 1 | 250.29 | 253.01 | 2.3248 | 60.59 | 1,027.68 | 5,483 MiB | `GPU-35e219d6` / 56°C | `7.4781 / 2.6201 / 0.7062 / 0.0339` | `0.1500 / 15.115` |
| `direct_ptr` | 512 | 1 | 186.21 | 188.89 | 1.4973 | 51.06 | 673.95 | 5,580 MiB | `GPU-b81f7046` / 65°C | `7.4811 / 2.5000 / 1.1226 / 0.0232` | `—` |
| `full_causal` | 1024 | 2 | 66.68 | 69.26 | 0.5853 | 7.90 | 558.96 | 4,850 MiB | `GPU-b81f7046` / 67°C | `7.4563 / 5.3890 / 0.0000 / 0.0000` | `—` |

## 2. Exact Turn-3 Repricing Formula (`<= 3,600.0 GPU-s`)

Using strict scheduler wall-clock seconds (`finished_at - started_at`, covering the Tier-L P1 checkpoint save-write interval):
- `S_spent_internal = 503.18 s (0.1398 h)` · **`S_spent_sched = 511.16 s (0.1420 h)`** (`+7.98 s` save/startup delta)
- `rem_all3 = 1,027.68 + 673.95 + 558.96 = 2,260.60 s` (`1.10 × rem_all3 = 2,486.65 s`)
- **`S_forecast_all3 (sched) = 511.16 + 2,486.65 + 240.00 = 3,237.81 GPU-s (0.8994 GPU-h) <= 3,600.0 GPU-s`** (`PASS = True`)
- Reference: `S_forecast_all3 (internal) = 3,229.83 GPU-s (0.8972 GPU-h)`; `S_forecast_2rdr (sched) = 2,622.96 GPU-s (0.7286 GPU-h)`.

## 3. Early Signal Snapshot (`dev@64`, `128` families, `dev_seed=202702`)

| Arm | `G0` (`rej_diff`) / `G1` | `FW_ppl` | `F1 iso / nb_iso` | `F2_ctrl M6` | `F3 typed` (`joint / bal / alias / pair / s1_fnull`) | `F3 learned` (`bal / alias`) |
| --- | :---: | ---: | ---: | ---: | --- | --- |
| `c4_rtr` | PASS (`0.0`) / PASS (`0.0`) | 2,210.8 | `0.117 / 0.117` | **1.000** | `0.172 / 0.799 / 0.789 / 0.578 / 0.000` (`0/0/0`) | `0.448 / 0.355` |
| `direct_ptr` | PASS (`—`) / PASS (`0.0`) | 2,178.8 | `0.125 / 0.125` | **1.000** | `0.516 / 0.908 / 0.895 / 0.789 / 0.031` (`0/0/0`) | `0.555 / 0.414` |
| `full_causal` | PASS (`—`) / PASS (`0.0`) | 2,123.4 | `0.055 / 0.055` | **1.000** | `0.000 / 0.503 / 0.500 / 0.000 / 1.000` (`0/0/0`) | `0.503 / 0.500` |

Action: Resume all 3 arms cleanly from `/home/erzhu419/mine_code/MEIS_v5/ckpts_w1b_v2/{arm}_s501/{arm}_s501.opt.pt` (`c4_rtr/direct_ptr: 96 -> 512`, `full_causal: 96 -> 1024`).
