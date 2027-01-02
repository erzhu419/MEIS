# MEIS v5 Week-1b-v4 — Charged 96-Update Canary Repricing Ledger

- **Decision**: **`GO_RESUME_C4_RTR_K4`** (`S_forecast = 1,740.09 GPU-s = 0.4834 GPU-h <= 1,800.0 GPU-s`, **`59.91 s` headroom**)
- **Code Commit**: `2342f4212daa05e1d73f0429af65f47d1f0b836d` (`origin/meis-v5-hegel-attention`, Tier-L Pass 1 `PASS_P0_ZERO`, `125/125` pytest on `jtl311linux`)
- **Hardware**: `jtl110gpu` (`GPU0: RTX 3080 Ti 12 GB`, `node007` excluded, `jtl110gpu2` untouched)
- **Prior Charged Tasks**:
  - `t246393` (pre-training v3 `K=1/2/4/8` read-only rescore): **`18.19 GPU-s`** (internal `15.74 s`, peak `710 MiB`)
  - `t246395` (`c4_rtr_s501` `K=4` `96u` canary, `dev=128f @ u=64`): **`286.80 GPU-s`** (internal `283.88 s`, peak `5,479 MiB`)

## 1. Canary Measurements (`u=96/512`, `dev=128f @ u=64`)

| Metric | Value | Threshold | Status |
| --- | ---: | ---: | :---: |
| `S_rescore` (`t246393`) | `18.19 s` | — | DONE |
| `S_canary96` (`t246395`) | `286.80 s` | — | DONE |
| `S_sched` (`S_rescore + S_canary96`) | `304.99 s` | — | OK |
| `t_75` (last 32 updates) | `2.3135 s/u` | — | OK (`+0.566 s/u` vs v3 `K=1`) |
| `E_64` (`dev@64` eval wall clock) | `69.49 s` | — | OK |
| `peak_vram_mib` | `5,479.0 MiB` | `< 11,059.2 MiB` | PASS |
| GPU UUID / Peak Temp | `GPU-35e219d6-005a-d858-7362-2822e62c35a0` / `59.0°C` | valid NVML | PASS |
| `G0` / `G1` (`dev@64`) | `0.0` (`rej=0.0`) / `0.0` | `PASS` | PASS |
| `u=96` Losses (`text / ans / route / valid`) | `7.4361 / 2.3499 / 0.7157 / 0.0397` | finite | PASS |
| `u=96` Reader (`dgrad / tau / lam_s / lam_e / eq_b`) | `0.00947 / 15.149 / 4.011 / 4.005 / 0.00335` | `dgrad > 0`, finite | PASS |

## 2. Exact Turn-5 Repricing Formula (`<= 1,800.0 GPU-s`)

$$S_{\mathrm{forecast}} = (S_{\mathrm{rescore}} + S_{\mathrm{canary96}}) + 1.10 (416\,t_{75} + E_{64}) + 300.0 = 304.99 + 1,135.10 + 300.00 = \mathbf{1,740.09\text{ GPU-s}\ (0.4834\text{ GPU-h})} \le 1,800.0$$

## 3. Early `dev@64` Signal (`128f`, `dev_seed=202702`)

| Metric | v3 `c4_rtr@64` (`K=1`) | v4 `c4_rtr@64` (`K=4`) | Delta |
| --- | ---: | ---: | ---: |
| `FW_ppl` | `2,182.5` | `2,198.8` | `+16.3` |
| `F3 typed` (`j / bal / pair_alias / pair_conf / s1_fnull / oth17`) | `0.477 / 0.898 / 0.805 / 0.672 / 0.000 / 321` | `0.469 / 0.892 / 0.781 / 0.641 / 0.000 / 332` | matched |
| `F3 learned` (`j / bal / pair_alias / pair_conf / s1_fnull / oth17`) | `0.000 / 0.549 / 0.000 / 0.664 / 0.000 / 736` | **`0.039 / 0.633 / 0.156 / 0.641 / 0.000 / 636`** | **`+3.9 / +8.4 / +15.6 pp`** |
