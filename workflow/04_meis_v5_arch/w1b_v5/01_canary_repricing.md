# MEIS v5 Week-1b-v5 — Charged 96-Update Canary Repricing Ledger

- **Decision**: **`GO_RESUME_C4_RTR_K4_SING_CE`** (`S_forecast = 1,714.93 GPU-s = 0.4764 GPU-h <= 1,800.0 GPU-s`, **`85.07 s` headroom**)
- **Code Commit**: `72c747d2bc59ff2bb3b10e3f504db1383bd471fe` (`origin/meis-v5-hegel-attention`, Tier-L Pass 1 `PASS_P0_ZERO`, `133/133` pytest on `jtl311linux`)
- **Hardware**: `jtl110gpu` (`GPU0: RTX 3080 Ti 12 GB`, `node007` excluded, `jtl110gpu2` untouched)
- **Canary Task**: `t246403` (`c4_rtr_s501`, `K=4 + L_sing`, `96u`, `dev=128f @ u=64`) — **`272.75 GPU-s`** (internal `270.06 s`, peak `5,483 MiB`)

## 1. Exact Turn-6 Repricing Formula (`<= 1,800.0 GPU-s`)

$$S_{\mathrm{forecast}} = S_{\mathrm{sched}} + 1.10 (416\,t_{75} + E_{64}) + 300.0 = 272.75 + 1,142.17 + 300.00 = \mathbf{1,714.93\text{ GPU-s}\ (0.4764\text{ GPU-h})} \le 1,800.0$$

## 2. Canary Telemetry & Early `dev@64` Signal (`128f`, `dev_seed=202702`)

| Metric | v3 `K=1` `@64/96` | v4 `K=4` `@64/96` | **v5 `K=4+L_sing` `@64/96`** |
| --- | ---: | ---: | ---: |
| `u=96` `dir_grad_norm` | `0.0412` | `0.00947` | **`0.04368`** (`4.6×` vs v4!) |
| `u=96` `bucket_tau` | `15.160` | `15.149` | `15.151` |
| `u=96` `route` loss | `0.4812` | `0.7157` | **`0.5715`** |
| `G0 (rej)` / `G1` | PASS (`0.0`) / PASS (`0.0`) | PASS (`0.0`) / PASS (`0.0`) | **PASS (`0.0`) / PASS (`0.0`)** |
| `FW_ppl` / `WT_ppl` | `2,182.5` / — | `2,198.8` / `3,658.6` | **`2,169.0` / `3,558.5`** |
| `F3 typed joint / bal / pair_alias / pair_conf` | `0.477 / 0.898 / 0.805 / 0.672` | `0.469 / 0.892 / 0.781 / 0.641` | **`0.578 / 0.934 / 0.867 / 0.766`** |
| `F3 learned joint / bal / pair_alias / pair_conf` | `0.000 / 0.549 / 0.000 / 0.664` | `0.039 / 0.633 / 0.156 / 0.641` | **`0.086 / 0.635 / 0.328 / 0.766`** |
| `peak_vram_mib` / `temp` | `5,487 MiB` / `58°C` | `5,479 MiB` / `59°C` | `5,483 MiB` / `57°C` |
