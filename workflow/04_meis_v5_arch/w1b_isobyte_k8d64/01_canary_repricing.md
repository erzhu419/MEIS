# MEIS v5 `W1B_ISOBYTE_K8D64` — Charged 96-Update Canary Repricing Ledger

- **Decision**: **`GO_RESUME_W1B_ISOBYTE_K8D64`** (`S_forecast = 1,731.68 GPU-s = 0.4810 GPU-h <= 1,800.0 GPU-s`, **`68.32 s` headroom**)
- **Code Commit**: `5aa96553332ee2cd2675328a1afc51c8f3ecbf29` (`origin/meis-v5-hegel-attention`, Tier-L Pass 1 `PASS_P0_ZERO`, `146/146` pytest on `jtl311linux`)
- **Hardware**: `jtl110gpu` (`GPU0: RTX 3080 Ti 12 GB`, `node007` excluded, `jtl110gpu2` untouched)
- **Canary Task**: `t246408` (`c4_rtr_s501`, `K=8, d_dir=64`, paired seed-501 init, `96u`, `dev=128f @ u=64`) — **`275.07 GPU-s`** (internal `272.25 s`, peak `5,487 MiB`)

## 1. Exact Turn-7 Repricing Formula (`<= 1,800.0 GPU-s`)

$$S_{\mathrm{forecast}} = S_{\mathrm{sched}} + 1.10 (416\,t_{75} + E_{64}) + 300.0 = 275.07 + 1,156.62 + 300.00 = \mathbf{1,731.68\text{ GPU-s}\ (0.4810\text{ GPU-h})} \le 1,800.0$$

## 2. Canary Telemetry & Early `dev@64` Signal (`128f`, `dev_seed=202702`)

| Metric | v4 `K4@128` | v5 `K4@128+L_s` | **`K8@64+L_s` (`W1B_ISOBYTE`)** |
| --- | ---: | ---: | ---: |
| `u=96` `dir_grad_norm` | `0.00947` | `0.04368` | **`0.03079`** |
| `u=96` `bucket_tau` | `15.149` | `15.151` | `15.196` |
| `u=96` `route` / `valid` loss | `0.7157 / 0.0397` | `0.5715 / 0.0275` | **`0.5548 / 0.0098`** |
| `G0 (rej)` / `G1` | PASS (`0.0`) / PASS (`0.0`) | PASS (`0.0`) / PASS (`0.0`) | **PASS (`0.0`) / PASS (`0.0`)** |
| `FW_ppl` / `WT_ppl` | `2,198.8 / 3,658.6` | `2,169.0 / 3,558.5` | `2,277.5 / 3,700.0` |
| `F3 typed joint / bal / pair_alias / pair_conf` | `0.469 / 0.892 / 0.781 / 0.641` | `0.578 / 0.934 / 0.867 / 0.766` | `0.430 / 0.881 / 0.758 / 0.609` |
| `F3 learned joint / bal / pair_alias / pair_conf` | `0.039 / 0.633 / 0.156 / 0.641` | `0.086 / 0.635 / 0.328 / 0.766` | `0.000 / 0.495 / 0.000 / 0.617` |
| `peak_vram_mib` / `temp` | `5,479 MiB` / `59°C` | `5,483 MiB` / `57°C` | `5,487 MiB` / `56°C` |
