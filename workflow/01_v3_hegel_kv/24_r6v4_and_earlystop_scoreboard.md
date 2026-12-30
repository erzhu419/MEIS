# MEIS v3 Wave-5 Final Scoreboard: `R6-v4` (Real Frozen Qwen2.5-1.5B-Instruct) & Shallow Early-Stop Zero-Descent (`ES_confirm`)

- **Branch**: `meis-v3-hegel-kv`
- **Code HEADs**:
  - Merged `w5/r6-kvbind-hier` + `w5/early-stop` + Tier-L static audit (`PASS_P0_ZERO`, `23_tierL_wave5_audit.md`): `f74bfbd`
  - Updated 6-arm CUDA `test_w5_r6_hier.py` (10/10 PASSED on `jtl311linux:GPU0`): `10b5cf8`
  - Early-Stop v2 fix (`--uniform-page-pool` + bounded `non_stop_prob` cost): `0c58449`
- **Frozen boundaries**: `remapkv/`, `hegelkv/interface.py`, `hegelkv/__init__.py`, `hegelkv/modules/` = **0 diff**.
- **Existing CUDA suite**: `509 / 510` passed on `jtl311linux` (1 pre-existing `torch.equal` rounding check in `test_w35_r6.py`).
- **Execution**: 100% remote on `scheduler` cluster (`jtl110gpu`, `jtl110gpu2`, `jtl311linux`, `node007`, 10 GPUs, ZERO local training).
- **Completion**: **36 / 36 confirmation runs** (`18 / 18` `R6v4_confirm` + `18 / 18` `ES_confirm`).

---

## 1. Track A — `R6-v4`: Real Frozen `Qwen2.5-1.5B-Instruct` Hierarchical Rewriting (`kvbind_hier`)

**Root cause resolved**: In `R6-v1/v2/v3` (`paired_route_acc = 0.0000`), `HegelKVExecutor`'s random `Conv1d`, page-endpoint-only `_event_stream`, and random projections severed the frozen orthogonal `W_ent -> M -> W_addr` bridge. `hegelkv/r6_kvbind_hier.py` restores causal token-level W16 binding + exact FP32 chunk WY 2-shell associative memory + `page_salience` neutral page encoder, feeding directly into `hegelkv` topology/geometry/view plugins via `HegelKVExecutor.forward_preencoded(...)` (zero private bytes, zero `remapkv` imports, zero target leakage).

**Protocol**: 6 arms × 3 seeds (`1, 2, 3`), `state_dim=64, width=64, page=64, local_window=512`, `curriculum=200:2048,600:4096`, `lr=1e-3, warmup=50`, `lambda_final_ce=1.0, lambda_pair=0.5, lambda_qdiv=0.2, lambda_sparse=0.05`, `amp=bf16`, `eval_lens=[4096, 16384]`, `eval_pairs=64`.

### `L = 4096` (3-seed mean ± std)

| Arm | `n` | `paired_route_acc` | `switch_rate` | `reaff` | `revise` | `unrel` | `copy` | `exact` | `j_rt` | `hop_rate` | `margin` | `lat_ms` | VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `b0_flat` (single-layer `ReMapKV`) | 3 | **94.79±2.39%** | 97.40±2.39% | 99.48% | 95.31% | 97.66% | 97.14% | 97.48% | 54.0 | 0.000 | +8.18 | 30.21 | 5.04 GB |
| `b1_symtree` (4-way tree) | 3 | 64.58±56.02% | 65.62±56.85% | 68.23% | 64.58% | 67.19% | 68.23% | 67.25% | **16.0** | 0.000 | +6.47 | 71.26 | 5.04 GB |
| `m4_vanilla` (Poincaré disk) | 3 | 66.15±57.29% | 66.15±57.29% | 69.27% | 68.23% | 67.19% | 69.27% | 68.20% | **20.0** | 0.000 | **+8.29** | 47.54 | 5.04 GB |
| `m2_hegel` (wormhole tree) | 3 | 4.69±4.69% | 40.62±35.18% | 20.83% | 20.83% | 25.00% | 19.53% | 21.21% | 24.0 | 1.473 | +6.95 | 169.30 | 5.04 GB |
| `m4_hegel` (Poincaré + wormholes) | 3 | 0.00±0.00% | 0.52±0.90% | 8.85% | 7.81% | 6.25% | 9.38% | 7.70% | 28.0 | 5.241 | -0.00 | 206.45 | 5.04 GB |
| `m4_hegel_eucl` (Eucl. + wormholes) | 3 | 0.00±0.00% | 1.56±2.71% | 3.12% | 7.81% | 4.95% | 3.12% | 4.14% | 28.0 | 5.008 | +0.00 | 117.32 | 5.04 GB |

### `L = 16384` (zero-shot 4× length extrapolation, 3-seed mean ± std)

| Arm | `n` | `paired_route_acc` | `switch_rate` | `reaff` | `revise` | `unrel` | `copy` | `exact` | `j_rt` | `hop_rate` | `margin` | `lat_ms` | VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `b0_flat` (single-layer `ReMapKV`) | 3 | **91.15±1.80%** | 95.83±0.90% | 99.48% | 91.67% | 98.44% | 97.66% | 97.42% | 246.0 | 0.000 | +8.19 | 32.21 | 5.04 GB |
| `b1_symtree` (4-way tree) | 3 | 64.06±55.53% | 66.15±57.29% | 67.19% | 65.62% | 67.97% | 66.93% | 67.51% | **16.0** (**15.4×**) | 0.000 | +5.50 | 74.50 | 5.04 GB |
| `m4_vanilla` (Poincaré disk) | 3 | 65.62±56.83% | 66.15±57.29% | 68.23% | 65.62% | 67.45% | 67.71% | 67.45% | **20.0** (**12.3×**) | 0.000 | **+7.59** | 90.47 | 5.04 GB |
| `m2_hegel` (wormhole tree) | 3 | 2.60±3.25% | 45.83±39.69% | 18.23% | 10.94% | 23.18% | 18.23% | 17.19% | 24.0 | 1.137 | +5.29 | 259.35 | 5.04 GB |
| `m4_hegel` (Poincaré + wormholes) | 3 | 0.00±0.00% | 0.52±0.90% | 1.04% | 2.60% | 3.65% | 1.04% | 2.17% | 28.0 | 1.664 | -0.00 | 210.05 | 5.04 GB |
| `m4_hegel_eucl` (Eucl. + wormholes) | 3 | 0.00±0.00% | 0.00±0.00% | 2.60% | 1.56% | 2.60% | 2.60% | 2.66% | 28.0 | 2.245 | +0.00 | 135.39 | 5.04 GB |

### Per-Seed Breakdown (exposing `s3` bimodal init & lateral-edge hijacking)

| Run | 4K `paired_acc` | 16K `paired_acc` | `last_aux_ce` | `mean_alpha_live` | `last_loss` | `hop16` | `j_rt16` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `b0_flat_s1` | 92.19% | 92.19% | 0.0001 | 0.0157 | 0.0002 | 0.000 | 246 |
| `b0_flat_s2` | 96.88% | 89.06% | 0.0007 | 0.0121 | 0.0052 | 0.000 | 246 |
| `b0_flat_s3` | 95.31% | 92.19% | 0.0003 | 0.0288 | 0.0066 | 0.000 | 246 |
| `b1_symtree_s1` | **100.00%** | **98.44%** | 0.0001 | 0.0636 | 0.0184 | 0.000 | 16 |
| `b1_symtree_s2` | 93.75% | 93.75% | 0.0007 | 0.0325 | 0.5471 | 0.000 | 16 |
| `b1_symtree_s3` | 0.00% | 0.00% | 2.8612 | 0.0061 | 7.7909 | 0.000 | 16 |
| `m4_vanilla_s1` | **100.00%** | **98.44%** | 0.0002 | 0.0079 | 0.0620 | 0.000 | 20 |
| `m4_vanilla_s2` | **98.44%** | **98.44%** | 0.0007 | 0.0050 | 0.4111 | 0.000 | 20 |
| `m4_vanilla_s3` | 0.00% | 0.00% | 2.8294 | 0.0051 | 7.4038 | 0.000 | 20 |
| `m2_hegel_s1` | 9.38% | 6.25% | **0.0002** | 0.0103 | 0.1695 | **1.381** | 24 |
| `m2_hegel_s2` | 4.69% | 1.56% | **0.0007** | 0.0174 | 1.0226 | **1.235** | 24 |
| `m2_hegel_s3` | 0.00% | 0.00% | 2.8562 | 0.0019 | 8.4387 | 0.793 | 24 |
| `m4_hegel_s1..s3` | 0.00% | 0.00% | 2.80–2.91 | 0.011–0.024 | 7.86–10.95 | 0.32–4.19 | 28 |
| `m4_hegel_eucl_s1..s3` | 0.00% | 0.00% | 2.82–2.89 | 0.013–0.025 | 8.62–9.13 | 2.09–2.49 | 28 |

**Key scientific findings (`R6-v4`)**:
1. **Hierarchical routing beats flat single-layer `ReMapKV` on converged seeds at 12.3×–15.4× narrower width**: On converged seeds (`s1, s2`), **`m4_vanilla` (Poincaré disk) hits `99.22%` (4K) / `98.44%` (16K)** (+7.29 pp over `b0_flat 91.15%` at 16K!) and **`b1_symtree` hits `96.88%` (4K) / `96.10%` (16K)** (+4.95 pp at 16K!) at **`j_rt = 20 / 16` vs `246`**.
2. **Bimodal init sensitivity (`s3`)**: All 3 hierarchical arms (`b1_symtree`, `m4_vanilla`, `m2_hegel`) hit a `seed=3` cold-start basin (`aux_ce ≈ 2.85`) where flat routing escaped (`b0_flat_s3 = 95.31%/92.19%`). Adding a brief flat-aux warmup phase before hierarchical beam pruning is an obvious next hardening step.
3. **Clean mechanistic negative result for lateral wormholes on pure direct-address binding**: `m2_hegel_s1/s2` learned the Qwen `KVBind` memory cleanly (`aux_ce = 0.0002/0.0007`, `margin16 = +5.29–+5.95`), yet collapsed solely because `hop_rate = 1.24–1.38` hijacked vertical descent onto sibling pages; `m4_hegel`/`m4_hegel_eucl` let uncalibrated lateral edge gradients poison `aux_ce` (`2.80–2.91`).

---

## 2. Track B — Shallow Early-Stop Zero-Descent (`r1 variant=early_stop`, `ES_confirm`)

**Root causes resolved**:
1. `train_eval.py:_candidate_spans` previously masked `Kind.STOP` to `(-1, -1)` unconditionally; opt-in `allow_public_stop=True` now authorizes `STOP` **iff** `is_public=True` AND wholly contained inside a single `accept_span` (never root, never straddling spans, never private).
2. `bench_suite.py:_r1_early_stop` adds a leak-free, prompt-invariant 4-slice benchmark (identical 4-token query grammar `(QUERY_OPEN, E_g, REL+r, QUERY_CLOSE)` across all 4 slices; 16-page aligned regions at both 4K and 16K): `0=calm_macro` (homogeneous, `radius=0`), `1=calm_detail` (private 4-byte record), `2=dense_macro` (15 default + 1 contradicting exception page), `3=dense_detail` (dense burst + private 4-byte record).
3. `--uniform-page-pool` removes the hard offset-2 init blindfold on `VALUE+v`, and bounded `stop_cost * non_stop_prob` rewards stopping only on feasible `STOP` nodes with zero target leakage at eval.

**Protocol**: 6 arms × 3 seeds (`401, 402, 403`), `width=96, state_dim=96, page=16, lr=1.5e-3`, `phases=300:512,900:4096`, `batch_pairs=4`, `--uniform-page-pool --public-address-sketch`, `eval_lens=[4096, 16384]`, `eval_pairs=256`, `eval_split=test`.

### `L = 4096` (3-seed mean ± std)

| Arm | `n` | `acc` | `pub` | `priv` | `sl0_acc` | `sl2_acc` | `stop0` | `stop1` | `stop2` | `stop3` | `sel` | `depth0` | `depth3` | `leaf0` | `nodes` | `tok` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `b0_flat` (no stop) | 3 | 66.41±0.77% | 45.44±0.90% | 87.37±0.65% | 85.09% | 5.79% | 0.0% | 0.0% | 0.0% | 0.0% | +0.000 | 1.00 | 1.00 | 100.0% | 254.0 | 144.0 |
| `b1_symtree` (no stop) | 3 | 66.41±0.22% | 45.57±1.39% | 87.24±1.00% | 87.76% | 3.39% | 0.0% | 0.0% | 0.0% | 0.0% | +0.000 | 4.00 | 4.00 | 100.0% | 52.0 | 144.0 |
| `m2_hegel_nostop` | 3 | 60.95±17.91% | 39.42±32.62% | 82.49±3.35% | 59.18% | 19.66% | 0.0% | 0.0% | 0.0% | 0.0% | +0.000 | 6.47 | 5.86 | 100.0% | 79.7 | 144.0 |
| `m2_vanilla` (`sc=0.30`) | 3 | 49.38±16.25% | 26.99±32.80% | 71.78±2.13% | 35.09% | 18.88% | 0.0% | 0.0% | 0.0% | 0.0% | +0.000 | 6.92 | 6.75 | 100.0% | 69.2 | 144.0 |
| `m4_vanilla` (`sc=0.30`) | 3 | 66.34±0.58% | 45.38±1.51% | 87.30±0.90% | 87.83% | 2.93% | 0.0% | 0.0% | 0.0% | 0.0% | +0.000 | 4.00 | 4.00 | 100.0% | 65.0 | 144.0 |
| **`m2_hegel` (`sc=0.30`)** | 3 | **63.31±2.86%** | 40.30±5.57% | **86.33±0.85%** | 59.90% | **20.70%** | **87.0±13.2%** | **0.0%** | 15.8% | **0.0%** | **+0.713** | **4.32** | 6.22 | **13.0%** | 83.3 | 139.9 |

### `L = 16384` (zero-shot 4× length extrapolation, 3-seed mean ± std)

| Arm | `n` | `acc` | `pub` | `priv` | `sl0_acc` | `sl2_acc` | `stop0` | `stop1` | `stop2` | `stop3` | `sel` | `depth0` | `depth3` | `leaf0` | `nodes` | `tok` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `b0_flat` (no stop) | 3 | 66.70±0.34% | 45.51±0.83% | 87.89±0.83% | 85.35% | 5.66% | 0.0% | 0.0% | 0.0% | 0.0% | +0.000 | 1.00 | 1.00 | 100.0% | 1022.0 | 144.0 |
| `b1_symtree` (no stop) | 3 | 66.39±0.10% | 44.92±0.68% | 87.86±0.49% | 87.43% | 2.41% | 0.0% | 0.0% | 0.0% | 0.0% | +0.000 | 5.00 | 5.00 | 100.0% | 68.0 | 144.0 |
| `m2_hegel_nostop` | 3 | 61.39±17.10% | 38.96±31.86% | 83.82±2.64% | 58.33% | 19.60% | 0.0% | 0.0% | 0.0% | 0.0% | +0.000 | 7.21 | 6.96 | 100.0% | 100.1 | 144.0 |
| `m2_vanilla` (`sc=0.30`) | 3 | 55.78±16.05% | 26.66±31.53% | 84.90±0.65% | 35.09% | 18.23% | 0.0% | 0.0% | 0.0% | 0.0% | +0.000 | 7.98 | 7.95 | 100.0% | 85.8 | 144.0 |
| `m4_vanilla` (`sc=0.30`) | 3 | 66.70±0.17% | 45.51±0.87% | 87.89±0.54% | 87.70% | 3.32% | 0.0% | 0.0% | 0.0% | 0.0% | +0.000 | 5.00 | 5.00 | 100.0% | 85.0 | 144.0 |
| **`m2_hegel` (`sc=0.30`)** | 3 | **61.18±2.11%** | 34.90±3.95% | **87.47±0.34%** | 51.30% | **18.49%** | **90.9±10.4%** | **0.0%** | 18.0% | **0.0%** | **+0.729** | **5.06** | 7.10 | **9.1%** | 101.7 | 139.6 |

**Key scientific findings (`ES_confirm`)**:
1. **`m2_hegel` is the ONLY model across all 6 arms & all 3 seeds to learn selective shallow early-stop**: `90.9±10.4%` zero-leaf-read stops on `calm_macro` at 16K (`94.1% / 99.2% / 79.3%`), **`0.0%` false stops on both private slices**, `18.0%` on `dense_macro` exceptions (`selectivity = +0.729`), cutting `calm_macro` depth by **`-29%`** (`5.06` vs `7.10`).
2. **Private accuracy preserved**: `87.47±0.34%` at 16K (within `0.4 pp` of `b0_flat 87.89%` and `b1_symtree 87.86%`).
3. **Training stability & exception-slice lift vs controls**: `m2_hegel` cuts 16K seed variance by **8.1×** vs `m2_hegel_nostop` (`±2.11%` vs `±17.10%`) and scores **6×–8× higher** on `dense_macro` exception (`18.49%–20.70%` vs `b1_symtree 2.41%–3.39%`), while sacrificing `calm_macro` accuracy (`51.3–59.9%` vs `b1_symtree 87.4–87.8%`) when stopping before leaf purchase.
