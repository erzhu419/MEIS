# MEIS v5 Week-1c — Charged `seed=511` `96u` Canary Repricing Report

- **Code Commit**: `a85020170f8aa56c9136db43e78b5c45886e3714` (`origin/meis-v5-hegel-attention`)
- **Python Runtime**: `/home/erzhu419/.venvs/scheduleurm-torch-bench/bin/python` (`Python 3.11.15`, `PyTorch 2.5.1+cu121`, `BF16=True`, `sm_86`)
- **Confirmation Isolation**: **`seed=202705` AND confirmation text offsets `>= 131,072` remain STRICTLY SEALED** (every canary ran `split='train'`, `eval_benchmark_seed=202799`, `text_val_offsets=0`, `long_probe_manifests` offsets `0`).
- **Pool**: `jtl110gpu` + `jtl110gpu2` (`node007` excluded; `t246392` on `jtl110gpu2:CPU` untouched).
- **Completion**: `11/11` done, `0` failed, `0` cancelled (wall span `~32m32s` across 4 concurrent RTX 3080 Ti GPUs).
- **Invariant Audit**: **`PASS (0 issues)`**

## 1. Per-Arm Canary Telemetry & Cost Inputs

| ID | Slot | Task | Node:GPU | Sched Wall (s) | Train (s) | $t_{75}$ (65–96) (s/u) | $E_a$ (s) | $D_a$ (s) | $O_a$ (s) | Peak VRAM (GiB) | Temp (°C) | 16K/32K | Extra / Activation Check |
| :---: | --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| `A0` | `A0_full_causal_s511` | `t246428` | `jtl110gpu:0` | 81.2 | 53.9 | 0.564 | 19.6 | 0.0 | 23.1 | 6.11 | 51.0 | OK/OK | - |
| `A1` | `A1_swa_256_s511` | `t246429` | `jtl110gpu2:1` | 114.2 | 79.7 | 0.828 | 27.9 | 0.0 | 19.7 | 6.04 | 72.0 | OK/OK | - |
| `A2` | `A2_local4_swa12_s511` | `t246430` | `jtl110gpu:1` | 126.0 | 90.1 | 1.005 | 27.4 | 0.0 | 25.5 | 6.16 | 64.0 | OK/OK | - |
| `A3` | `A3_c3_loglinear_s511` | `t246431` | `jtl110gpu2:0` | 179.7 | 108.9 | 1.151 | 64.1 | 0.0 | 20.3 | 6.21 | 66.0 | OK/OK | - |
| `A4` | `A4_c1_sparse_s511` | `t246432` | `jtl110gpu:0` | 353.0 | 146.5 | 1.654 | 198.9 | 0.0 | 22.8 | 6.82 | 60.0 | OK/OK | pc=6.88, lp_sum=3072 |
| `A5` | `A5_c1_diff_s511` | `t246433` | `jtl110gpu2:1` | 339.4 | 133.6 | 1.408 | 199.4 | 0.0 | 19.3 | 6.69 | 73.0 | OK/OK | pc=6.88, lp_sum=3072, diff_lam=0.1690 |
| `A6` | `A6_direct_ptr_s511` | `t246434` | `jtl110gpu:1` | 369.3 | 143.8 | 1.611 | 217.3 | 0.0 | 24.8 | 6.26 | 65.0 | OK/OK | - |
| `A7` | `A7_c2_fixed_s511` | `t246435` | `jtl110gpu2:0` | 360.2 | 132.6 | 1.378 | 221.1 | 0.0 | 19.7 | 6.32 | 64.0 | OK/OK | - |
| `A8` | `A8_c4_rtr_K1_D128_s511` | `t246436` | `jtl110gpu2:1` | 1143.1 | 166.3 | 1.746 | 251.6 | 716.6 | 25.9 | 6.87 | 71.0 | OK/OK | build=30.5us, lookup=83.9us, k=1, d=128, vecB=256 |
| `A9` | `A9_c4_rtr_K4_D128_s511` | `t246437` | `jtl110gpu:0` | 1213.0 | 179.9 | 1.938 | 255.9 | 767.6 | 28.8 | 6.85 | 61.0 | OK/OK | build=32.7us, lookup=87.7us, k=4, d=128, vecB=1024 |
| `A10` | `A10_c4_rtr_K8_D64_s511` | `t246438` | `jtl110gpu:1` | 1382.4 | 199.5 | 2.205 | 256.3 | 916.3 | 31.1 | 6.99 | 67.0 | OK/OK | build=35.1us, lookup=93.7us, k=8, d=64, vecB=1024 |

## 2. Turn-8 Repricing Formula (`11` Arms × `3` Seeds, `1,440` Remaining Updates / Arm)

$$S_{\mathrm{forecast}} = S_{\mathrm{ledger}} + 1.10 \sum_{a=0}^{10} \left[1440\,t_{75,a} + 3(E_a + D_a) + O_a\right]$$

| Component | Raw Measured (GPU-s) | `depth3_4`-Adjusted (`1.15× E_a`, `1.25× D_a`) (GPU-s) |
| --- | ---: | ---: |
| `S_ledger` (11 charged canaries) | `5,661.6` (`1.573` GPU-h) | `5,661.6` (`1.573` GPU-h) |
| Training tail (`1440 × t_75`) | `22,302.3` (`6.195` GPU-h) | `22,302.3` (`6.195` GPU-h) |
| Eval (`3 × E_a`) | `5,217.9` (`1.449` GPU-h) | `6,000.6` (`1.667` GPU-h) |
| Diagnostics (`3 × D_a`, `A8–A10`) | `7,201.5` (`2.000` GPU-h) | `9,001.9` (`2.501` GPU-h) |
| Overhead (`O_a = 3 × O_1`) | `260.9` (`0.072` GPU-h) | `260.9` (`0.072` GPU-h) |
| **`S_forecast` (`×1.10` margin)** | **`44,142.5` (`12.262` GPU-h)** | **`46,983.9` (`13.051` GPU-h)** |
| **Verdict** | **`GO_WITH_OVERRUN (36,000–57,600 GPU-s / 10.0–16.0 GPU-h)`** | **`GO_WITH_OVERRUN (36,000–57,600 GPU-s / 10.0–16.0 GPU-h)`** |

*(With 4 concurrent RTX 3080 Ti cards, wall-clock remaining ≈ `2.87` h adjusted / `2.67` h raw.)*

## 3. Host Thermal & `W02` Paired-Init Verification

- **`jtl110gpu`** (`n=6` canaries): `t_75` mean=`1.496` s/u (min `0.564`, max `2.205`), peak temp mean=`61.3°C` (max `67.0°C`).
- **`jtl110gpu2`** (`n=5` canaries): `t_75` mean=`1.302` s/u (min `0.828`, max `1.746`), peak temp mean=`69.2°C` (max `73.0°C`).
- **`W02` Paired Init**: `backbone_sha256` unique count across `A0..A10` = `1` (`5795f4f473e2c372...`); `A8==A9` full_sha256 = `True`; `A8==A9==A10` rng_sha256 = `True`.
- **Opt checkpoints**: `11/11` `<slot_id>.opt.pt` confirmed present on executing host for exact `96->512` continuation.

## 4. Non-Confirmation Timing Fixture Snapshot (`u=96`, `seed=202799`, NOT Confirmation!)

| ID | Final Loss | FW PPL (`offset=0`) | F1 `std` | F1 `isolated` | F2 `M4` | Diag `d1` FP32 / BF16 |
| :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `A0` | 4.296 | 2093.11 | 0.000 | 0.061 | 0.000 | - |
| `A1` | 4.295 | 2082.56 | 0.000 | 0.061 | 0.000 | - |
| `A2` | 4.293 | 2037.27 | 0.000 | 0.061 | 0.000 | - |
| `A3` | 4.299 | 2088.47 | 0.000 | 0.068 | 0.000 | - |
| `A4` | 3.906 | 2131.49 | 0.000 | 0.111 | 0.000 | - |
| `A5` | 3.832 | 2135.26 | 0.000 | 0.137 | 0.000 | - |
| `A6` | 3.397 | 2151.06 | 0.000 | 0.129 | 0.000 | - |
| `A7` | 3.098 | 2139.90 | 0.000 | 0.291 | 0.000 | - |
| `A8` | 3.043 | 2122.77 | 0.000 | 0.320 | 0.002 | 0.503 / 0.503 |
| `A9` | 3.225 | 2137.24 | 0.000 | 0.268 | 0.000 | 0.508 / 0.508 |
| `A10` | 3.197 | 2132.49 | 0.000 | 0.229 | 0.000 | 0.503 / 0.503 |

## 5. Pre-Launch Verification Tasks Footnote (Excluded from Training `S_ledger`)

| Task | Node | Exit | Wall (s) | Description |
| :---: | :---: | :---: | ---: | --- |
| `t246425` | `jtl110gpu` | `2` | 3.8 | Week-1c full Ampere CUDA BF16 pytest + schema smoke (W09) |
| `t246426` | `jtl110gpu` | `1` | 151.6 | Week-1c full Ampere CUDA BF16 pytest + schema smoke (W09, py3.11) |
| `t246427` | `jtl110gpu` | `0` | 19.5 | Week-1c A8/A9/A10 CUDA BF16 + schema smoke |
- Pre-launch verification subtotal: **`174.9` GPU-s** (`0.049` GPU-h). Combined `S_ledger + pre-launch = 5,836.5` GPU-s (`1.621` GPU-h).
