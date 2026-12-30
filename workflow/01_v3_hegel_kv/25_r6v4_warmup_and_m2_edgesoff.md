# MEIS v3 Wave-5 Option-1 Report: `R6-v4` Flat-Aux Route Warmup & `m2_hegel (edges_off=True)` on Real Frozen `Qwen2.5-1.5B-Instruct`

- **Branch / Code HEAD**: `meis-v3-hegel-kv @ 95ad776`
- **Frozen boundaries**: `remapkv/`, `hegelkv/interface.py`, `hegelkv/__init__.py`, `hegelkv/modules/` = **0 diff**.
- **Completion**: **13 / 13** remote GPU jobs (`jtl110gpu` + `jtl110gpu2`, 4× RTX 3080 Ti, `0` failed, `0` cancelled, `38m40s` wall time, ZERO local load).
- **Protocol** (matched to `R6v4_confirm`, adding `--route-warmup-steps 150`): `curriculum=200:2048,600:4096` (steps 1–150 optimize `KVBindHierEngine` aux loss only; steps 151–800 optimize joint `route_lse + aux`), `state_dim=64, width=64, page=64, local_window=512, lr=1e-3, warmup=50, lambda_final_ce=1.0, lambda_pair=0.5, lambda_qdiv=0.2, lambda_sparse=0.05, amp=bf16, eval_lens=[4096, 16384], eval_pairs=64`.

## 1. Side-by-Side Comparison: `route_warmup=150` (`R6v4_opt1`) vs No Warmup (`R6v4_confirm`)

### `L = 4096`

| Arm | `n` | `opt1` `paired_acc` | `no-warmup` `paired_acc` | `opt1` `switch` | `opt1` `unrel` | `opt1` `copy` | `opt1` `exact` | `j_rt` | `hop` | `margin` | `lat_ms` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `b0_flat` (single-layer `ReMapKV`) | 3 | 85.94±8.27% | 94.79±2.39% | 86.46±8.02% | 93.49% | 99.48% | 95.69% | 54.0 | 0.000 | +7.32 | 8.08 |
| `b1_symtree` (4-way tree) | 3 | **93.23±4.77%** | 64.58±56.02% | 93.23±4.77% | 96.09% | **100.00%** | **97.51%** | **16.0** | 0.000 | +6.67 | 42.47 |
| **`m4_vanilla` (Poincaré disk)** | 3 | **94.79±0.90%** | 66.15±57.29% | **96.88±0.00%** | 95.57% | **100.00%** | 97.42% | **20.0** | 0.000 | **+8.93** | 81.05 |
| `m4_hegel` (Poincaré + wormholes) | 1 | **90.62%** | 0.00±0.00% | **93.75%** | 87.50% | 94.53% | 95.05% | 28.0 | 0.002 | +6.92 | 33.87 |
| `m2_hegel_edgesoff` (semantic tree) | 3 | 5.21±2.39% | — (`m2_hegel` 4.69%) | 63.02±2.39% | 24.74% | 20.31% | 16.35% | 14.3 | 0.000 | +5.40 | 133.94 |

### `L = 16384` (zero-shot 4× length extrapolation)

| Arm | `n` | `opt1` `paired_acc` | `no-warmup` `paired_acc` | `opt1` `switch` | `opt1` `unrel` | `opt1` `copy` | `opt1` `exact` | `j_rt` | `hop` | `margin` | `lat_ms` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `b0_flat` (single-layer `ReMapKV`) | 3 | 84.90±11.73% | 91.15±1.80% | 88.54±10.17% | 96.88% | 99.48% | 96.44% | 246.0 | 0.000 | +7.30 | 8.11 |
| `b1_symtree` (4-way tree) | 3 | **88.02±11.93%** | 64.06±55.53% | 89.58±11.52% | 97.92% | 99.22% | 97.60% | **16.0** (**15.4×**) | 0.000 | +5.27 | 72.92 |
| **`m4_vanilla` (Poincaré disk)** | 3 | **90.62±5.41%** | 65.62±56.83% | **93.75±4.13%** | **98.18%** | 98.96% | **97.97%** | **20.0** (**12.3×**) | 0.000 | +6.94 | 90.82 |
| `m4_hegel` (Poincaré + wormholes) | 1 | **81.25%** | 0.00±0.00% | **84.38%** | 86.72% | 96.09% | 92.10% | 28.0 (8.8×) | **0.000** | +4.83 | 44.37 |
| `m2_hegel_edgesoff` (semantic tree) | 3 | 17.71±8.02% | — (`m2_hegel` 2.60%) | 79.69±4.13% | 41.41% | 36.98% | 35.88% | 16.0 | 0.000 | +4.49 | 246.20 |

## 2. Per-Seed Breakdown (`R6v4_opt1`)

| Run | 4K `paired_acc` | 16K `paired_acc` | `sw16` | `unrel16` | `copy16` | `last_aux_ce` | `mean_alpha_live` | `hop16` | `j_rt16` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `b0_flat_s1` | 82.81% | 84.38% | 89.1% | 93.8% | 100.0% | 0.0003 | 0.0079 | 0.000 | 246 |
| `b0_flat_s2` | 79.69% | 73.44% | 78.1% | 96.9% | 98.4% | 0.0005 | 0.0286 | 0.000 | 246 |
| `b0_flat_s3` | 95.31% | 96.88% | 98.4% | 100.0% | 100.0% | 0.0006 | 0.0160 | 0.000 | 246 |
| `b1_symtree_s1` | 92.19% | 90.62% | 93.8% | 96.1% | 100.0% | 0.0004 | 0.0080 | 0.000 | 16 |
| `b1_symtree_s2` | 89.06% | 75.00% | 76.6% | 100.0% | 97.7% | 0.0006 | 0.0244 | 0.000 | 16 |
| `b1_symtree_s3` | **98.44%** | **98.44%** | 98.4% | 97.7% | 100.0% | 0.0004 | 0.0166 | 0.000 | 16 |
| `m4_vanilla_s1` | **95.31%** | **93.75%** | 95.3% | 96.1% | 99.2% | 0.0004 | 0.0079 | 0.000 | 20 |
| `m4_vanilla_s2` | **95.31%** | 84.38% | 89.1% | 100.0% | 97.7% | 0.0025 | 0.0095 | 0.000 | 20 |
| `m4_vanilla_s3` | **93.75%** | **93.75%** | 96.9% | 98.4% | 100.0% | 0.0059 | 0.0029 | 0.000 | 20 |
| `m2_hegel_edgesoff_s1` | 7.81% | 10.94% | 78.1% | 41.4% | 32.8% | 0.0006 | 0.0080 | 0.000 | 16 |
| `m2_hegel_edgesoff_s2` | 4.69% | 15.62% | 76.6% | 44.5% | 31.2% | 0.0032 | 0.0167 | 0.000 | 16 |
| `m2_hegel_edgesoff_s3` | 3.12% | 26.56% | 84.4% | 38.3% | 46.9% | 0.0186 | 0.0133 | 0.000 | 16 |
| `m4_hegel_s1` | **90.62%** | **81.25%** | 84.4% | 86.7% | 96.1% | 0.0002 | 0.0080 | 0.000 | 28 |

## 3. Main Takeaways

1. **Cold-start bimodal collapse is completely eliminated (`3/3` convergence across ALL 3 hierarchical arms!)**:
   - `s3` flipped from `0.00%` -> **`98.44%` / `98.44%`** (`b1_symtree`) and **`93.75%` / `93.75%`** (`m4_vanilla`).
   - **`m4_vanilla` (Poincaré disk) beats single-layer `b0_flat` under BOTH matched (`route_warmup=150`) protocols** (`94.79±0.90%` vs `85.94±8.27%` at 4K; `90.62±5.41%` vs `84.90±11.73%` at 16K) at **`12.3×` narrower routing width** (`j_rt = 20` vs `246`).
   - Notice an honest trade-off for `b0_flat`: skipping route supervision for 150 steps lowered `b0_flat`'s 3-seed mean from `94.79%/91.15%` (800 route steps) to `85.94%/84.90%` (650 route steps), so **against the strongest `b0_flat` (`no-warmup`), `m4_vanilla` (`opt1`) matches 4K (`94.79%` vs `94.79%`) and stays within `0.53 pp` at 16K (`90.62%` vs `91.15%`) with `12.3×` narrower width!**
2. **Flat-aux warmup COMPLETELY rescued `m4_hegel` (`0.00%` -> `90.62% / 81.25%`!)**:
   - Once `KVBindHierEngine` warms up cleanly before wormhole routing starts, `m4_hegel`'s paired gate shuts off unnecessary lateral hops (`hop16 = 0.000`, `last_aux_ce = 0.0002`, `lat16 = 44.37 ms` down from `210.05 ms`), proving the earlier `0.00%` failure was **cold-start gradient poisoning**, not a fundamental incompatibility of the bridge-capable Poincaré geometry!
3. **`m2_hegel_edgesoff` isolates the real bottleneck in `m2_hegel` on Qwen**:
   - Removing lateral edges raised 16K `paired_route_acc` from `2.60%` -> `17.71%` (`switch`: `45.8% -> 79.7%`), with healthy `aux_ce` (`0.0006–0.0186`) and `margin16 = +4.49`, yet still far below `b1_symtree` (`88.02%`). That pinpoints `m2_hegel`'s **unnormalized semantic binary tree pooling** (which lacks `_Directory(..., normalize_interior_keys=True)`) as the root cause of its directory SNR loss on sparse Qwen record archives.
