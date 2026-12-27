# Stage 4B Decisive 4K Canary Analysis (`HEAD = 66dc685`)

## 1. Provenance & Verification Anchors
- **Repository**: `https://github.com/erzhu419/MEIS` · Branch: `meis-v2-concentric-kv`
- **Stage 4B Code Commit**: `0f9f338a626c162005c66f421b4628511e337b94` (`249/249` pytest, Codex `read-only` audit `P0=0, P1=0` in `workflow/03_diagnosis/batch_002b/29_stage4b_audit.md`)
- **Stage 4B Archived Ledgers Commit**: `66dc685328fc30354194defb3c476975a67b9065`
  - `remapkv/runs/phase2_gate2/turn4_stage4b/matched_eta0.json`
  - `remapkv/runs/phase2_gate2/turn4_stage4b/matched_eta1.json`
  - `remapkv/runs/phase2_gate2/turn4_stage4b/matched_interactions.json`
  - `remapkv/runs/phase2_gate2/turn4_stage4b/original_standard.json`
- **Frozen Benchmark Integrity**: `remapkv/phase2_benchmark.py` SHA-256 unchanged (`c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`).
- **Standalone Zero-Recurrent Calibration Gates (Both Passed Before Any Canary Training)**:
  - **Stage C1B (Joint Local+Remote Reader, `calibrate_local=True`)**: `shared_reader_sha256 = 6dd02648695c37a9c0b77626098e3cc79a03f86dbb1528506fba68c0d9c51d3c` · `remote_copy_exact = 100.00%` · `local_control = 99.61%` · `local_revision = 99.61%` (`4K`, lag `32–64`) · step-0 transfer on untrained 4K serial arms: `100.0%` selected-page copy, `95.3–96.1%` local accuracy.
  - **Stage C1 (Standard Copy Reader, `calibrate_local=False`)**: `shared_reader_sha256 = 3e65763ba4d5bd9f321167f5fd543bf0731351f096f893f4e0d96eb7be995251` · `payload_exact_accuracy = 100.00%`.

---

## 2. Headline Results (1,024 Fresh 4K Pairs per Arm, 2,000-Step Fresh Cosine, `use_read_norm=False`, `soft_fraction=0.0`, `full_admission=True`, `reader_lr_scale=0.15`)

### A. Primary Paired 32-Bit Exact Copy `P(Y)` & Decomposition `P(H), P(Y|H)`

| Condition | Arm | `P(Y)` (Paired Exact) | `P(H)` (Paired Page) | `P(Y\|H)` | Ctrl / Rev | `un_deg` (pp) | `D_col` (nats) | Local Ctrl / Rev | Nuisance Writes/Seq | Decode (ms/tok) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`matched_eta0`** (`C1B`, $\eta=0$) | `A0` | 0.00% | 0.00% | — | 0.0 / 0.0% | +0.00 | 0.000 | 1.7 / 1.7% | — | 1.953 |
| | `A2 (laNSA)` | 30.18% | 30.18% | 100.00% | 44.3 / 61.7% | -0.59 | 0.531 | 1.6 / 1.5% | 21.04 | 2.405 |
| | `A3 (Residual)` | 57.81% | 58.01% | 99.66% | 71.1 / 77.3% | +0.39 | 0.493 | 1.4 / 1.4% | 0.08 | 3.058 |
| | `A7 (Slot)` | 63.57% | 63.96% | 99.39% | 72.0 / 87.3% | -0.29 | 0.344 | 1.4 / 1.4% | 0.38 | 2.469 |
| | **`A4 (ReMapKV)`** | **79.79%** | **79.98%** | **99.76%** | **85.1 / 92.9%** | **-0.10** | **0.316** | 1.8 / 1.2% | **0.13** | **2.940** |
| **`matched_eta1`** (`C1B`, $\eta=1$) | `A0` | 0.00% | 0.00% | — | 0.0 / 0.0% | +0.00 | 0.000 | 100.0 / 100.0% | — | 1.993 |
| | `A2 (laNSA)` | 27.05% | 27.44% | 98.58% | 40.0 / 57.7% | +0.10 | 0.420 | 100.0 / 100.0% | 20.37 | 2.346 |
| | `A3 (Residual)` | 56.93% | 57.03% | 99.83% | 68.8 / 77.4% | +1.07 | 0.443 | 99.9 / 99.9% | 0.67 | 3.042 |
| | `A7 (Slot)` | 33.11% | 35.84% | 92.37% | 46.6 / 68.8% | +0.59 | 0.312 | 100.0 / 99.9% | 1.20 | 2.714 |
| | **`A4 (ReMapKV)`** | **75.29%** | **75.29%** | **100.00%** | **82.6 / 89.6%** | **-1.17** | **0.372** | **100.0 / 100.0%** | **0.05** | **2.947** |
| **`original_standard`** (`C1`, no local) | `A0` | 0.00% | 0.00% | — | 0.0 / 0.0% | +0.00 | 0.000 | N/A | — | 1.916 |
| | `A2 (laNSA)` | 74.22% | 74.32% | 99.87% | 79.4 / 91.3% | -0.29 | 0.523 | N/A | 1.39 | 2.437 |
| | `A3 (Residual)` | 81.54% | 81.54% | 100.00% | 86.9 / 93.0% | +0.78 | 0.349 | N/A | 0.05 | 4.036 |
| | `A7 (Slot)` | 71.00% | 72.17% | 98.38% | 73.7 / 92.0% | -0.59 | 0.405 | N/A | 0.17 | 2.507 |
| | **`A4 (ReMapKV)`** | **85.45%** | **85.45%** | **100.00%** | **90.2 / 93.9%** | **+0.10** | **0.273** | N/A | **0.05** | **2.908** |

### B. Exact `A4` Advantage & Matched Contention Interaction $I$
- **`matched_eta0`**: `A4` beats strongest competitor (`A7`) by **`+16.21 pp`**, `A3` by **`+21.97 pp`**, `A2 (laNSA)` by **`+49.61 pp`**.
- **`matched_eta1`** (all arms at `99.9–100.0%` local probe accuracy!): `A4` beats strongest competitor (`A3`) by **`+18.36 pp`**, `A7` by **`+42.19 pp`**, `A2 (laNSA)` by **`+48.24 pp`**.
- **`original_standard`** (no local probe, Stage C1 reader): `A4` beats strongest competitor (`A3`) by **`+3.91 pp`**, `A2` by **`+11.23 pp`**, `A7` by **`+14.45 pp`**, AND wins `modality_only` (`92.2% vs 81.2%`, `+11.0 pp`) and `quoted_hypothetical` (`96.9% vs 90.6%`, `+6.3 pp`).
- **Matched Interaction $I(\text{A4 vs comp}) = (P_{\eta=1}(\text{A4}) - P_{\eta=1}(\text{comp})) - (P_{\eta=0}(\text{A4}) - P_{\eta=0}(\text{comp}))$**:
  - `I(A4 vs A7) = +25.98 pp` (massive contention collapse on `A7`: `63.57% -> 33.11%`)
  - `I(A4 vs A3) = -3.61 pp` (because `A4` ALREADY beat `A3` by `+21.97 pp` at `eta=0` and maintained `+18.36 pp` at `eta=1`!)
  - `I(A4 vs A2) = -1.37 pp` (because `A4` ALREADY beat `A2` by `+49.61 pp` at `eta=0` and maintained `+48.24 pp` at `eta=1`!)

---

## 3. Root-Cause Diagnosis of Two Key Scientific Findings

### Finding 1: Why Did `A4` Already Beat `A3` by `+22.0 pp` and `A2` by `+49.6 pp` Even at `matched_eta0`?
Compare `original_standard` (Stage C1 reader) vs. `matched_eta0` (Stage C1B joint reader, identical `η=0` remote-only loss):
- In `original_standard`, `Stage C1` never trained `reader.local`, so `reader.local` starts random and `A2/A3/A7` can overwrite the residual stream `first_ffn(x + delta)` freely. Even there, `A4` still wins by **`+3.91 pp`** over `A3` (`85.45% vs 81.54%`) and **`-21.8%` lower `D_collateral`** (`0.273 vs 0.349`).
- In `matched_eta0`, `Stage C1B` initializes an **active, calibrated local-attention pathway** (`reader.local` + `fuse` + `mix` + `second_ffn`, protected by `reader_lr_scale=0.15`), raising Step-1 `task` loss from `11.8` to `16.7` across all arms. Injecting recurrent state updates into the shared residual stream (`x + delta`) immediately perturbs `reader.local` (`swap_post_fork_kv` `local_output_l2_diff = 0.89–2.30` for `A2/A3/A7` vs **`0.0000` for `A4`**!). This residual collision degrades `A2`'s key geometry (`eff_rank: 6.26 -> 4.05`, `diff_cos: 0.319 -> 0.622`, `nuisance_writes: 1.39 -> 21.04`) and slows `A3` (`81.5% -> 57.8%`), whereas `A4`'s side-channel bypasses `first_ffn`, `second_norm`, and `reader.local` completely (`79.8%`).
- Under active local supervision (`matched_eta1`), `A4` preserves `100.0%` local probe accuracy, `0.0%` `local_flip_rate` under `swap_recurrent_state`, `100.0%` `local_accuracy_post_swap`, `D_local_swap = 0.0073`, and `0.05` nuisance writes — while maintaining a **`+18.36 pp`** lead over `A3`, **`+42.19 pp`** over `A7`, and **`+48.24 pp`** over `A2`.

### Finding 2: Convergence & Plateau Diagnostics (`1500 -> 1750 -> 2000`)
- All serial arms had `plateau=False` strictly because the `1500 -> 1750` window still moved by `+1.8` to `+9.6 pp`.
- In the **final `1750 -> 2000` interval**:
  - `original_standard`: `A4 (+0.20 pp, dCE=-0.008)`, `A3 (+0.39 pp, dCE=-0.014)`, `A2 (+0.20 pp, dCE=-0.016)`, `A7 (+0.78 pp, dCE=-0.024)` — **ALL converged cleanly**!
  - `matched_eta0`: `A4 (-0.20 pp, dCE=-0.015)`, `A7 (0.00 pp, dCE=-0.020)`, `A2 (+0.78 pp, dCE=-0.044)`, `A3 (+1.95 pp, dCE=-0.021)`.
  - `matched_eta1`: `A4 (+1.17 pp, dCE=-0.015)`, `A7 (+0.98 pp, dCE=-0.027)`, `A3 (+2.15 pp, dCE=-0.035)`, `A2 (+2.15 pp, dCE=-0.059)`.
- **Implication for 3-Seed 4K Pilot**: `2,500` steps (or `2,000–3,000` steps once accelerated 5×–10× via portable Triton scans + 5–6 parallel cluster GPUs!) will guarantee full convergence across every arm without compute pressure, and lets us also test **whether `matched_eta0` vs `original_standard` gap on `A2/A3` closes with `3,000` steps or persists as an asymptotic residual-contention wall**!
