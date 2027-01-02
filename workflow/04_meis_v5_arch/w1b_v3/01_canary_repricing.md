# MEIS v5 Week-1b-v3 — Charged 96-Update Canary Repricing Ledger

- **Decision**: **`GO_RESUME_BOTH_READERS`** (`S_forecast = 2,808.90 GPU-s = 0.7803 GPU-h <= 3,600.0 GPU-s`, **`791.10 s` headroom**)
- **Code Commit**: `6e684e1f54e71bf9c742ff8a45a7cbaae7128d78` (`origin/meis-v5-hegel-attention`, Tier-L Pass 2 `PASS_P0_ZERO`, `113/113` pytest on `jtl311linux`)
- **Hardware**: `jtl110gpu` (`2 × RTX 3080 Ti 12 GB`, `node007` excluded, `jtl110gpu2` untouched)
- **Canary Jobs**: `t246382` (`c4_rtr`), `t246383` (`direct_ptr`) — **`2 done, 0 failed, 0 cancelled`** in `5m 26s` wall clock.

## 1. Per-Arm Canary Measurements (`u=96/512`, `dev=128f @ u=64`)

| Arm | `sched_wall` (s) | `int_spent` (s) | `t_75` (s/u) | `E_64` (s) | `rem` (s) | Peak VRAM | GPU UUID / Temp | `u=96` Losses (`text/ans/route/valid`) | `lam_s / lam_e / eq_b / dgrad / tau` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| `c4_rtr` | 253.47 | 250.56 | 1.7475 | 70.42 | 797.37 | 5,487 MiB | `GPU-35e219d6` / 58°C | `7.4759 / 2.4635 / 0.4812 / 0.0340` | `4.015 / 4.005 / 0.0017 / 0.0412 / 15.160` |
| `direct_ptr` | 222.92 | 220.04 | 1.7216 | 61.46 | 777.65 | 5,577 MiB | `GPU-b81f7046` / 66°C | `7.4789 / 2.6428 / 1.3482 / 0.0291` | `4.014 / 4.007 / 0.0034 / — / —` |

## 2. Exact Turn-4 Repricing Formula (`<= 3,600.0 GPU-s`)

$$S_{\mathrm{forecast}} = S_{\mathrm{sched}} + 1.10 \sum_{i=1}^{2}(416\,t_{75,i} + E_{64,i}) + 600 = 476.38 + 1,732.52 + 600.00 = \mathbf{2,808.90\text{ GPU-s}\ (0.7803\text{ GPU-h})} \le 3,600.0$$

## 3. Explosive Early `dev@64` Signal (`128f`, `dev_seed=202702`)

| Arm | `G0 (rej)` / `G1` | `FW_ppl` | `F3 typed` (`j / bal / pair_alias / pair_conf / s1_fnull / oth17`) | `F3 learned` (`j / bal / pair_alias / pair_conf / s1_fnull / oth17`) |
| --- | :---: | ---: | --- | --- |
| `c4_rtr` | PASS (`0.0`) / PASS (`0.0`) | 2,182.5 | **`0.477` / `0.898` / `0.805` / `0.672` / `0.000`** / 321 | `0.000` / `0.549` / `0.000` / **`0.664`** / `0.000` / 736 |
| `direct_ptr` | PASS (`—`) / PASS (`0.0`) | 2,189.8 | **`0.547` / `0.927` / `0.883` / `0.766` / `0.000`** / 233 | **`0.062` / `0.794` / `0.523` / `0.766` / `0.000`** / 393 |

*(Compare `direct_ptr@64` learned `pair_alias = 0.008` in v2 vs **`0.523`** in v3 — a **`65×`** jump already at update 64!)*
