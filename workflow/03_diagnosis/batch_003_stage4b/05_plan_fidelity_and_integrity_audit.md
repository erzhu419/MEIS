# Turn-5 Tier-W Plan-Fidelity, Stage 4B Results & Cluster Acceleration Dossier (`ReMapKV` / MEIS v2.1.1)

**Response Language**: Please respond strictly in **English**.

---

## 1. Repository, Provenance & Frozen-Asset Integrity
- **Repository**: `https://github.com/erzhu419/MEIS` · Branch: `meis-v2-concentric-kv`
- **Stage 4B Archived Ledgers Commit**: `66dc685328fc30354194defb3c476975a67b9065`
  - `remapkv/runs/phase2_gate2/turn4_stage4b/matched_eta0.json`
  - `remapkv/runs/phase2_gate2/turn4_stage4b/matched_eta1.json`
  - `remapkv/runs/phase2_gate2/turn4_stage4b/matched_interactions.json`
  - `remapkv/runs/phase2_gate2/turn4_stage4b/original_standard.json`
- **Stage 4B Code Commit**: `0f9f338a626c162005c66f421b4628511e337b94` (`249/249` pytest, independent `read-only` audit `P0=0, P1=0` in `workflow/03_diagnosis/batch_002b/29_stage4b_audit.md`).
- **Perf & Cluster Detour #2 Commit** (pushed immediately alongside this dossier): portable IEEE-FP32 Triton scans (`remapkv/triton_scans.py`), bounded eval cache, resumable multi-GPU sharding (`remapkv/phase2_experiment.py`), cluster launchers (`remapkv/scripts/{cluster_env.sh,build_pilot_manifest.py,bench_triton_speedup.py}`), and `106` new parity/regression/sharding tests (`355/355` local CUDA pytest PASS; `105/105` remote CUDA pytest PASS on `jtl110gpu2`, `jtl311linux`, and `jtl110gpu`).
- **Frozen Benchmark & MEIS v1 Integrity**:
  - `remapkv/phase2_benchmark.py` SHA-256 **UNCHANGED**: `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`.
  - Frozen MEIS v1 directories (`phase1_mvp/`..`phase5_evaluation/`, `paper*/`, `boxing-gym/`, `reference/`): **ZERO DIFF**.
  - Existing tests (`test_gate0_math.py`, `test_benchmark_phase1.py`, `test_phase2.py`): **ZERO DIFF**.

---

## 2. Turn-4 `CONDITIONAL GO` Plan-Fidelity Audit Matrix

| Turn-4 Mandate (`24_web_turn4_diagnosis.md`) | Status | Exact Implementation & Empirical Proof |
| :--- | :--- | :--- |
| Fix cross-regime RNG confound (`local_head` init order + matched $\eta \in \{0, 1\}$) | **EXACT** | `local_head` moved strictly last in `Phase2Model.__init__` (verified byte-identical shared weights); `stage4b_canary.py` reuses identical `initial_state_sha256` per arm across `matched_eta0` and `matched_eta1`. |
| Standalone zero-recurrent Stage C1B joint local+remote calibration on unchanged `phase2_benchmark.py` (0 prefix blocks, `>=99.5%` remote, `>=90%` local) | **EXACT** | Passed on fresh 4K pairs (`lag 32–64`): **`100.00%` remote copy**, **`99.61% / 99.61%` local control/revision** (`local_ce = 0.0305`, value-token attention mass `0.708`, SHA `6dd02648695c37a9...`); step-0 transfer on untrained 4K serial arms: `100.0%` selected-page copy, `95.3–96.1%` local accuracy. |
| Fresh 2,000-step cosine 4K canary (`1,024` final pairs, 5 dev checkpoints, plateau screening, post-fusion `D_local_swap` & `local_flip_rate`, exact interaction $I$) | **EXACT** | All 15 runs completed & archived in `66dc685` (`matched_eta0`, `matched_eta1`, `original_standard`, `matched_interactions`). |
| Strict `use_read_norm=False`, `soft_fraction=0.0`, `full_admission=True`, `reader_lr_scale=0.15` across ALL arms | **EXACT** | Identical across `A0, A2, A3, A4, A7`; `P(Y|H) = 98.4–100.0%` on all 4 serial arms (`92.4%` on contention-collapsed `A7`). |
| Perf & Cluster Detour #2 (1.5h -> minutes before 3-seed / 5-seed scaling) | **EXACT (Equivalence-Preserving)** | All 3 recurrent families (`A2`, `A3/A4`, `A7`) fused symmetrically in IEEE-FP32 Triton (`40/40` `tl.dot(..., allow_tf32=False)`); single-token `decode_step` untouched so `profile_decode` remains 100% fair; full-model loss diff `0.0`, max grad diff `4.77e-7` (`rel 1.52e-7`). |

---

## 3. Decisive Stage 4B Empirical Results (`66dc685`, 1,024 Fresh 4K Pairs per Arm)

### A. Complete Primary, Contention, Collateral & Write-Selectivity Table

| Condition | Arm | `P(Y)` (Paired Exact) | `P(H)` (Paired Page) | `P(Y\|H)` | Ctrl / Rev | `un_deg` (pp) | `D_col` (nats) | Local Ctrl / Rev | `swap_state` Redir / `loc_flip` / `D_loc_sw` | `swap_kv` `loc_diff` | Nuisance Writes/Seq | Decode (ms/tok) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`matched_eta0`** (`C1B`, $\eta=0$) | `A0` | 0.00% | 0.00% | — | 0.0 / 0.0% | +0.00 | 0.000 | 1.7 / 1.7% | — | 0.0000 | — | 1.953 |
| | `A2 (laNSA)` | 30.18% | 30.18% | 100.00% | 44.3 / 61.7% | -0.59 | 0.531 | 1.6 / 1.5% | 30.2% / 6.3% / 0.101 | 2.2993 | 21.04 | 2.405 |
| | `A3 (Residual)` | 57.81% | 58.01% | 99.66% | 71.1 / 77.3% | +0.39 | 0.493 | 1.4 / 1.4% | 57.8% / 0.6% / 0.117 | 0.8930 | 0.08 | 3.058 |
| | `A7 (Slot)` | 63.57% | 63.96% | 99.39% | 72.0 / 87.3% | -0.29 | 0.344 | 1.4 / 1.4% | 63.6% / 42.1% / 0.555 | 1.0148 | 0.38 | 2.469 |
| | **`A4 (ReMapKV)`** | **79.79%** | **79.98%** | **99.76%** | **85.1 / 92.9%** | **-0.10** | **0.316** | 1.8 / 1.2% | **79.8%** / 9.5% / 0.204 | **0.0000** | **0.13** | **2.940** |
| **`matched_eta1`** (`C1B`, $\eta=1$) | `A0` | 0.00% | 0.00% | — | 0.0 / 0.0% | +0.00 | 0.000 | 100.0 / 100.0% | — | 0.0000 | — | 1.993 |
| | `A2 (laNSA)` | 27.05% | 27.44% | 98.58% | 40.0 / 57.7% | +0.10 | 0.420 | 100.0 / 100.0% | 27.1% / 0.0% / 0.004 | 1.0540 | 20.37 | 2.346 |
| | `A3 (Residual)` | 56.93% | 57.03% | 99.83% | 68.8 / 77.4% | +1.07 | 0.443 | 99.9 / 99.9% | 56.9% / 0.05% / 0.003 | 2.0623 | 0.67 | 3.042 |
| | `A7 (Slot)` | 33.11% | 35.84% | 92.37% | 46.6 / 68.8% | +0.59 | 0.312 | 100.0 / 99.9% | 33.1% / 0.15% / 0.014 | 0.3535 | 1.20 | 2.714 |
| | **`A4 (ReMapKV)`** | **75.29%** | **75.29%** | **100.00%** | **82.6 / 89.6%** | **-1.17** | **0.372** | **100.0 / 100.0%** | **75.3% / 0.0% / 0.007** | **0.0000** | **0.05** | **2.947** |
| **`original_standard`** (`C1`, no local) | `A0` | 0.00% | 0.00% | — | 0.0 / 0.0% | +0.00 | 0.000 | N/A | — | 0.0000 | — | 1.916 |
| | `A2 (laNSA)` | 74.22% | 74.32% | 99.87% | 79.4 / 91.3% | -0.29 | 0.523 | N/A | 74.0% / N/A | 2.7504 | 1.39 | 2.437 |
| | `A3 (Residual)` | 81.54% | 81.54% | 100.00% | 86.9 / 93.0% | +0.78 | 0.349 | N/A | 81.5% / N/A | 1.3482 | 0.05 | 4.036 |
| | `A7 (Slot)` | 71.00% | 72.17% | 98.38% | 73.7 / 92.0% | -0.59 | 0.405 | N/A | 71.0% / N/A | 1.2322 | 0.17 | 2.507 |
| | **`A4 (ReMapKV)`** | **85.45%** | **85.45%** | **100.00%** | **90.2 / 93.9%** | **+0.10** | **0.273** | N/A | **85.4%** / N/A | **0.0000** | **0.05** | **2.908** |

### B. Key Headline Margins, Matched Interaction $I$, Stress Slices & Plateau Check
1. **Unanimous `A4 (ReMapKV)` Victory Across ALL 3 Conditions**:
   - **`matched_eta0`**: `A4` beats strongest competitor (`A7`) by **`+16.21 pp`**, `A3` by **`+21.97 pp`**, `A2 (laNSA)` by **`+49.61 pp`**.
   - **`matched_eta1`** (all arms `99.9–100.0%` local probe accuracy!): `A4` beats strongest competitor (`A3`) by **`+18.36 pp`**, `A7` by **`+42.19 pp`**, `A2 (laNSA)` by **`+48.24 pp`**, with **`0.0%` local flip**, **`100.0%` post-swap local accuracy**, **`100.0%` `P(Y|H)`**, **`0.05` nuisance writes** (13× cleaner than `A3`, 400× cleaner than `A2`).
   - **`original_standard`** (no local probe, Stage C1 reader): `A4` beats strongest competitor (`A3`) by **`+3.91 pp`**, `A2` by **`+11.23 pp`**, `A7` by **`+14.45 pp`**, AND wins `modality_only` (`92.2% vs 81.2%`, `+11.0 pp`) and `quoted_hypothetical` (`96.9% vs 90.6%`, `+6.3 pp`), while cutting `D_collateral` by `-21.8%` (`0.273 vs 0.349`).
   - **Causal attribution**: `swap_post_fork_kv` `redir = 0.0%` on every arm; `swap_address_correction` matches `swap_recurrent_state` to `vs_state_route_l2_diff = 0.00000` on `A3/A4`; `swap_post_fork_kv` `local_output_l2_diff = 0.0000` ONLY on `A4` (`0.35–2.75` on `A2/A3/A7`).
2. **Matched Interaction $I(\text{A4 vs comp}) = (P_{\eta=1}(\text{A4}) - P_{\eta=1}(\text{comp})) - (P_{\eta=0}(\text{A4}) - P_{\eta=0}(\text{comp}))$**:
   - `I(A4 vs A7) = +25.98 pp` (`A7` collapses `-30.47 pp` under active local loss!).
   - `I(A4 vs A3) = -3.61 pp` and `I(A4 vs A2) = -1.37 pp` — **CRITICAL MECHANISM INSIGHT**: why did `A2` (`74.2% -> 30.2%`) and `A3` (`81.5% -> 57.8%`) ALREADY lose massively at `matched_eta0` (`η=0`) compared to `original_standard`, while `A4` barely moved (`85.5% -> 79.8% -> 75.3%`)?
     - Because `Stage C1B` initializes an **active, calibrated local-attention pathway** (`reader.local`, `fuse`, `mix`, `second_ffn`, protected at `0.15×` LR). Even at `η=0`, injecting `delta` into the shared residual stream `first_ffn(x + delta)` immediately collides with the pre-existing local-attention consumer (`local_output_l2_diff = 0.89–2.30`), destabilizing `A2`'s key geometry (`eff_rank: 6.26 -> 4.05`, `diff_cos: 0.319 -> 0.622`, `nuisance_writes: 1.39 -> 21.04`) and slowing `A3`. In contrast, `A4`'s side-channel bypasses `first_ffn`, `second_norm`, and `reader.local` completely (`local_output_l2_diff = 0.0000`).
     - **Important Honest Check**: Because `matched_eta0` also protects `_WARM_LOCAL_PREFIXES` (`reader.local.`, `local_head.`) at `0.15×` LR (via `calibrate_local=True`), we want your advice on whether the 3-seed pilot should keep `calibrate_local=True` strictly paired with `residual_contention` (`η=1`) vs `standard_revision` (`C1`, no local probe), AND whether a `3,000`-step check on `matched_eta0`/`matched_eta1` is needed to confirm the `A4 vs A3` gap does not close with longer training!
3. **Plateau Screening (`1500 -> 1750 -> 2000`)**:
   - All serial arms triggered `plateau=False` solely on the `1500 -> 1750` window (`+1.8` to `+9.6 pp`).
   - On the final **`1750 -> 2000`** window:
     - `original_standard`: `A4 (+0.20 pp, dCE=-0.008)`, `A3 (+0.39 pp, dCE=-0.014)`, `A2 (+0.20 pp, dCE=-0.016)`, `A7 (+0.78 pp, dCE=-0.024)` — **all converged**.
     - `matched_eta0`: `A4 (-0.20 pp, dCE=-0.015)`, `A7 (0.00 pp, dCE=-0.020)`, `A2 (+0.78 pp, dCE=-0.044)`, `A3 (+1.95 pp, dCE=-0.021)`.
     - `matched_eta1`: `A4 (+1.17 pp, dCE=-0.015)`, `A7 (+0.98 pp, dCE=-0.027)`, `A3 (+2.15 pp, dCE=-0.035)`, `A2 (+2.15 pp, dCE=-0.059)`.
4. **Global-Rule Slices Remain Near Floor (`0–8%`)**: Notice `global_rule_compatible` / `incompatible_perm` / `plus_local_churn` are still `0–8%` on ALL single-state Stage-1 arms (`A2/A3/A4/A7`), cleanly preserving headroom for Stage 2 Concentric `ReMapKV` (`A6`, Gate 3) after Gate 2 passes!

---

## 4. Perf & Cluster Acceleration Detour #2 (Cross-Cluster Verified)
To eliminate the 1.5h single-GPU bottleneck before launching multi-seed 4K/16K runs, we fused all three recurrent scans symmetrically in IEEE-FP32 Triton (`40/40` `tl.dot(..., allow_tf32=False)`, zero changes to `decode_step` / `profile_decode`) and added atomic checkpoints/resume, verified reader caching, and multi-GPU `scheduler.py` sharding across our 7-GPU cluster (`2× RTX 3080 Ti` on `jtl110gpu2`, `2× RTX 3080 Ti` on `jtl110gpu`, `2× RTX 2080` on `jtl311linux`, `1× RTX 4060` on `local`):

| Node / GPU (PyTorch / Triton) | `A4` 4K `B=4` Train (`ms/step`) | `A4` 4K `B=4` Eval (`ms/step`) | `A4` 16K `B=1` Train (`ms/step`) | Test Suite |
| :--- | :---: | :---: | :---: | :--- |
| **`jtl110gpu2`** (`2× 3080 Ti`, `2.5.1 / 3.1.0`) | 259.9 → **31.15** (**8.34×**, 2k=62s) | 70.86 → **7.59** (**9.33×**) | 7,130 → **66.7** (**106.9×**) | **105/105 PASS** |
| **`jtl311linux`** (`2× 2080 SM75`, `2.5.1 / 3.1.0`) | 285.3 → **40.05** (**7.12×**, 2k=80s) | 82.91 → **10.26** (**8.08×**) | 7,221 → **89.1** (**81.1×**) | **105/105 PASS** |
| **`jtl110gpu`** (`2× 3080 Ti`, `2.5.1 / 3.1.0`) | *(same 3080 Ti stack)* | *(same)* | *(same)* | **105/105 PASS** |
| **`local`** (`RTX 4060`, `2.8.0 / 3.4.0`) | 193.7 → **36.81** (**5.26×**, 2k=74s) | 48.57 → **12.13** (**4.01×**) | 8,187 → **62.4** (**131.2×**) | **355/355 PASS** |

- **Equivalence**: Full-model 4K & 16K training loss diff = **`0.0`**, max grad diff = **`4.77e-7`** (`rel 1.52e-7`), plus a live Triton 3.1.0 `TRAIN=False` compiler bug caught on `jtl110gpu2` and fixed to **`0.000e+00`** bitwise exactness across both Triton 3.1.0 and 3.4.0.
- **Projected Cluster Wall-Clock**: Full **3-seed × 5-arm × 2-regime 4K pilot** (30 shards, 2,500–3,000 steps each) will now finish in **~15–20 minutes wall-clock** across our cluster; full **5-seed 4K + 16K confirmation** (100 shards) will finish in **~45–60 minutes wall-clock**!

---

## 5. Specific Strategic Decisions Requested for Turn-5 Review
Please critically audit our Stage 4B results and give us a **concrete GO / CONDITIONAL GO / STOP verdict** plus recommendations on:
1. **Formal Turn-5 Verdict on Stage 4B → 3-Seed 4K Pilot**: Do the Stage 4B results (`A4` winning `+18.36 pp` on `matched_eta1` with `100%` local accuracy, `+16.21 pp` on `matched_eta0`, and `+3.91 pp` on `original_standard`) clear the Turn-4 kill-switch and authorize launching the **3-seed 4K pilot**?
2. **Convergence Budget & Protocol Lock for the 3-Seed 4K Pilot**:
   - Since `A2/A3` still moved `+2.15 pp` in `1750 -> 2000` on `matched_eta1` (and training is now `5×–8×` faster!), should we lock **`steps = 3000`** (fresh cosine, `B=4` at 4K) so EVERY arm clearly plateaus (`< 1 pp` final interval) and no reviewer can claim `A3/A2` was merely under-trained?
   - Should the 3-seed 4K pilot run **both** `standard_revision` (`Stage C1`) and `residual_contention` (`Stage C1B, η=1`) across `A0, A1, A2, A3, A4, A7` (or `A0, A2, A3, A4, A7` — let us know if `A1` should be included in the 3-seed pilot for complete 6-arm coverage)?
3. **Addressing the `matched_eta0` vs `original_standard` Structural Contention Discovery**:
   - Should we explicitly report **both** regimes (`standard_revision` where `A4 > A3` by ~`+4 pp` and `residual_contention` where `A4 > A3` by ~`+18 pp`) as a unified two-regime mechanistic story (showing that activating a calibrated local-attention pathway immediately creates residual contention for `A2/A3/A7`, even before/under active local supervision), OR should we also check 1 quick ablation (`matched_eta0` with `reader.local` unfrozen at `1.0×` LR vs `0.15×` LR) to separate "sticky C1B LR" from "intrinsic residual collision"?
4. **4K → 16K Confirmation Batch Size & Step Alignment (`B=4` vs `B=1`)**:
   - Look at `load_prior()` in `phase2_experiment.py`: it enforces matching `batch_size` and `steps` between 4K and 16K confirmation. With our new `131×` 16K Triton speedup (`62–89 ms/step` at `B=1`, peak `713 MiB` VRAM!), even **`B=2` or `B=4` at 16K** easily fits in `12 GB` VRAM on our `4× RTX 3080 Ti` (`jtl110gpu2` + `jtl110gpu`) in ~`3–5 min` per arm! Should we run **both 4K and 16K confirmation at `B=4` (or `B=2`)** on the homogeneous `4× RTX 3080 Ti` pool (avoiding `B=1` variance AND guaranteeing 100% identical `RTX 3080 Ti` hardware across all 5 seeds at both 4K and 16K!!)?
5. **Propose ≥2 Concrete Next-Step Paths** (including any subtle failure mode or reviewer attack we haven't anticipated yet!).
