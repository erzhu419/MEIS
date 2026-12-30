# MEIS v3 External SOTA Head-to-Head Benchmark (`Quest`, `SnapKV`, `Mean-Key`, `StreamingLLM`, `Full KV`) on Frozen `Qwen2.5-1.5B-Instruct`

- **Branch / Code HEAD**: `meis-v3-hegel-kv @ b70a7fe` (`sota_bench` added in `46a4d29` + ChatML/`ans_substr_num` in `8c237a8` + portable launcher `1295a3d` + SM75 chunked prefill `94d3d9d` / `b70a7fe`)
- **Tier-L Static Read-Only Codex Audit**: [`26_tierL_sota_audit.md`](26_tierL_sota_audit.md) -> **`VERDICT: PASS_P0_ZERO`**
- **Remote CUDA Tests**: `jtl311linux` GPU0 -> `hegelkv/tests/test_sota_bench.py` **8 / 8 PASSED** (`6.36–7.99s`)
- **Frozen Boundaries**: `remapkv/`, `hegelkv/interface.py`, `hegelkv/__init__.py`, `hegelkv/modules/` = **0 diff** vs `6b63f81`
- **Completeness**: **202 / 202 JSONs** across 4 GPU servers (`jtl110gpu`, `jtl110gpu2`, `jtl311linux`, `node007`), **0 NaN/Inf**, **0 missing runs**, **0 local compute** (`r6_evicted 36/36`, `r6_retained 36/36`, `longmemeval_ku 34/34`, `nolima 36/36`, `meis_eval 48/48`, `ckpts 12/12`).
- **Backbone**: Frozen `Qwen2.5-1.5B-Instruct` (`L=28, H_q=12, H_kv=2, d=128`, `bf16`, `page_size=64, local_window=512, sink_pages=1`).
- **External SOTA References**:
  - **Quest** (`arXiv:2406.10774`, ICML 2024; `mit-han-lab/Quest/evaluation/quest_attention.py`): layers `0..1` dense; layers `2..27` exact `(k_min, k_max)` bounding-box upper bound (`quest_flat` = cached-prefix mode, `quest_decode` = official decode-only dense-prompt mode).
  - **Quest-HierTree** (this harness): training-free 4-ary recursive `(k_min, k_max)` bounding-box tree with admissible top-down beam search (`beam_w = max(4, 2*K)`).
  - **SnapKV** (`arXiv:2404.14469`, NeurIPS 2024): question observation-window softmax attention pooled with `avg_pool1d(k=5)`, static top-K pages across decode.
  - **Mean-Key**: centroid `k_mean` page scoring on layers `2..27`.
  - **StreamingLLM**: sink page 0 + 512-token local window (`K=0`).

---

## 1. Suite A — End-to-End Frozen `Qwen2.5-1.5B-Instruct` Generation on `R6-Evicted` & `R6-Retained` (`test` split, `n=64` pairs)

All MEIS checkpoints trained strictly on `split="train"` (`route_warmup=150`, `curriculum=200:2048,600:4096`) and evaluated on held-out `split="test"` (`12/12` converged!). In `meis`, ONLY the single routed `Kind.LEAF` page (`K=1`, `dense_early_layers=0`) enters the frozen Qwen reader.

### `R6-Evicted` (Directive Page Replaced & Physically Excluded Across All 28 Layers) — `L = 4096`

| Method | `n` | `Route` | **`PairedGen`** | `MeanGen` | `Stale` | `Unrel` | `GoldRec` | **`j_rt`** | `ms/tok`* | `VRAM (MB)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`MEIS b1_symtree` (K=1)** | 3 | **100.00±0.00%** | **87.50±0.00%** | **92.71±0.37%** | **0.00±0.00%** | 91.67±0.74% | **100.00%** | **15.9±0.1** | 35.9 | 6108 |
| **`MEIS m4_vanilla` (K=1)** | 3 | **99.48±0.74%** | **86.98±0.74%** | **92.19±0.64%** | **0.26±0.37%** | 91.67±0.74% | 99.74% | **19.8±0.1** | 34.5 | 6108 |
| `MEIS b0_flat` (K=1) | 3 | 97.92±2.95% | 85.42±2.95% | 91.15±1.47% | 1.04±1.47% | 91.15±0.97% | 98.96% | 54.0±0.0 | 31.0 | 3419 |
| `MEIS m4_hegel` (K=1) | 3 | 96.88±2.55% | 84.38±2.55% | 91.15±0.97% | 1.30±0.97% | 89.06±3.38% | 98.44% | 27.2±0.3 | 40.4 | 6108 |
| *`oracle_page` (K=1, upper)* | 1 | — | *87.50%* | *92.19%* | *0.00%* | *92.19%* | *100.00%* | *0.0* | 37.6 | 5680 |
| `full_kv` (100% KV) | 1 | — | **0.00%** | 24.22% | 24.22% | 46.88% | 100.00% | 54.0 | 30.4 | 5680 |
| `streaming_llm` (K=0) | 1 | — | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.0 | 29.3 | 5680 |
| `quest_flat` (K=1 / 4 / 8) | 1 | — | **0.00%** | 1.56 / 7.81 / 14.06% | 1.56 / 7.81 / 14.06% | 4.69 / 18.75 / 37.50% | 28.3 / 59.6 / 83.4% | 54.0 | 32.6–115.3 | 3338 |
| `quest_decode` (K=1 / 4 / 8) | 1 | — | **0.00%** | 2.34 / 10.94 / 19.53% | 2.34 / 10.94 / 19.53% | 6.25 / 29.69 / 39.06% | 24.3 / 62.3 / 85.5% | 54.0 | 33.6–121.3 | 3338 |
| `quest_hiertree` (K=1 / 4 / 8) | 1 | — | **0.00%** | 0.78 / 9.38 / 14.06% | 0.78 / 9.38 / 14.06% | 3.12 / 21.88 / 37.50% | 26.2 / 59.7 / 83.4% | 34.0 / 50.0 / 72.0 | 49.4–68.6 | 3338 |
| `snapkv` (K=1 / 4 / 8) | 1 | — | **0.00%** | 0.00 / 10.16 / 17.19% | 0.00 / 10.16 / 17.19% | 4.69 / 12.50 / 31.25% | 9.6 / 51.8 / 82.7% | 54.0 | 32.6–35.0 | 3338 |
| `mean_key` (K=1 / 4 / 8) | 1 | — | **0.00%** | 3.91 / 4.69 / 6.25% | 3.91 / 4.69 / 6.25% | 9.38 / 6.25 / 25.00% | 15.3 / 45.0 / 73.8% | 54.0 | 118.1–120.7 | 3338 |

### `R6-Evicted` — `L = 16384` (Zero-Shot 4× Length Extrapolation)

| Method | `n` | `Route` | **`PairedGen`** | `MeanGen` | `Stale` | `Unrel` | `GoldRec` | **`j_rt`** | `ms/tok`* | `VRAM (MB)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`MEIS b1_symtree` (K=1)** | 3 | **97.92±1.95%** | **31.77±0.74%** | **55.99±0.37%** | **0.26±0.37%** | 49.48±0.37% | **98.96%** | **16.0±0.0** (**15.4×**) | 35.8 | 4966 |
| **`MEIS m4_vanilla` (K=1)** | 3 | **96.88±3.38%** | **31.25±0.00%** | **55.73±0.74%** | **0.52±0.74%** | **50.00±0.00%** | 98.18% | **20.0±0.0** (**12.3×**) | 45.8 | 4966 |
| `MEIS m4_hegel` (K=1) | 3 | 90.62±4.60% | 30.73±0.74% | 54.69±0.64% | 1.04±0.74% | 46.88±2.30% | 95.31% | **28.0±0.0** (**8.8×**) | 37.5 | 4966 |
| `MEIS b0_flat` (K=1) | 3 | 94.27±4.48% | 30.21±0.74% | 54.69±1.69% | 1.04±0.74% | 49.48±0.37% | 97.14% | 246.0±0.0 | 30.8 | 4799 |
| *`oracle_page` (K=1, upper)* | 1 | — | *31.25%* | *56.25%* | *0.00%* | *50.00%* | *100.00%* | *0.0* | 82.3 | 3876 |
| `full_kv` (100% KV) | 1 | — | **0.00%** | 14.84% | 14.84% | 28.12% | 100.00% | 246.0 | 60.9 | 3876 |
| `streaming_llm` (K=0) | 1 | — | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.0 | 65.7 | 3876 |
| `quest_flat` (K=1 / 4 / 8) | 1 | — | **0.00%** | 1.56 / 3.91 / 3.91% | 1.56 / 3.91 / 3.91% | 0.00 / 4.69 / 9.38% | 17.5 / 42.6 / 65.9% | 246.0 | 66.6–122.4 | 3876 |
| `quest_decode` (K=1 / 4 / 8) | 1 | — | **0.00%** | 1.56 / 5.47 / 10.16% | 1.56 / 5.47 / 10.16% | 3.12 / 7.81 / 20.31% | 18.5 / 46.1 / 68.6% | 246.0 | 70.8–97.0 | 3876 |
| `quest_hiertree` (K=1 / 4 / 8) | 1 | — | **0.00%** | 0.00 / 4.69 / 3.12% | 0.00 / 4.69 / 3.12% | 0.00 / 6.25 / 12.50% | 16.8 / 45.4 / 65.9% | 52.0 / 84.0 / 146.0 | 52.6–84.0 | 3876 |
| `snapkv` (K=1 / 4 / 8) | 1 | — | **0.00%** | 0.00 / 4.69 / 7.03% | 0.00 / 4.69 / 7.03% | 0.00 / 6.25 / 17.19% | 3.4 / 26.0 / 49.9% | 246.0 | 66.6–92.1 | 3876 |
| `mean_key` (K=1 / 4 / 8) | 1 | — | **0.00%** | 0.00 / 3.91 / 3.12% | 0.00 / 3.91 / 3.12% | 0.00 / 3.12 / 3.12% | 5.1 / 18.9 / 28.7% | 246.0 | 120.2–122.2 | 3876 |

### `R6-Retained` (Directive Page Retained in KV Cache) — `L = 4096` & `L = 16384`

| Method | 4K `Route` | 4K **`PairedGen`** | 4K `MeanGen` | 4K `Stale` | 4K `j_rt` | 16K `Route` | 16K **`PairedGen`** | 16K `MeanGen` | 16K `Stale` | 16K `j_rt` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`MEIS b1_symtree` (K=1)** | **100.00%** | **89.06±0.00%** | **93.75±0.00%** | **0.00%** | **15.9** | **97.92%** | **36.46±2.66%** | **59.38±1.69%** | **0.26%** | **16.0** |
| **`MEIS m4_vanilla` (K=1)** | **99.48%** | **88.54±0.74%** | **93.49±0.37%** | **0.26%** | **19.8** | **96.88%** | **33.33±0.74%** | **57.03±0.00%** | **0.52%** | **20.0** |
| `MEIS b0_flat` (K=1) | 97.92% | 86.98±2.95% | 92.71±1.47% | 1.04% | 54.0 | 94.27% | 32.29±0.74% | 55.73±1.33% | 0.78% | 246.0 |
| `MEIS m4_hegel` (K=1) | 96.88% | 85.94±2.55% | 92.19±1.28% | 1.30% | 27.2 | 90.62% | 33.33±0.74% | 56.77±0.97% | 1.04% | 28.0 |
| *`oracle_page` (K=1)* | — | *89.06%* | *94.53%* | *0.00%* | *0.0* | — | *32.81%* | *57.03%* | *0.00%* | *0.0* |
| `full_kv` (100% KV) | — | 14.06% | 31.25% | 9.38% | 55.0 | — | 4.69% | 21.88% | 4.69% | 247.0 |
| `quest_decode` (K=8, best ext.) | — | 6.25% | 26.56% | 9.38% | 55.0 | — | 0.00% | 14.06% | 5.47% | 247.0 |
| `snapkv` (K=8) | — | 4.69% | 17.97% | 3.12% | 55.0 | — | 0.00% | 10.94% | 3.12% | 247.0 |
| `quest_flat` (K=8) | — | 3.12% | 25.00% | 5.47% | 55.0 | — | 0.00% | 6.25% | 3.91% | 247.0 |
| `quest_hiertree` (K=8) | — | 3.12% | 25.00% | 5.47% | 73.0 | — | 0.00% | 7.81% | 3.91% | 146.0 |
| `mean_key` (K=8) | — | 1.56% | 16.41% | 5.47% | 55.0 | — | 0.00% | 2.34% | 3.12% | 247.0 |

---

## 2. Suite B — Real Public `LongMemEval (knowledge-update)` (`n=75/78` @ 8K, `n=78/78` @ 16K, ChatML, Zero-Training)

*(`4K` skipped: `0/78` items fit full evidence pairs `min=3968, med=6036, max=9159` tokens; `LatRec` / `StaleOnly` saturate at `100% / 0%` across all non-streaming methods because taking the union over 96 layer-head slots `L20–27 × H0–11` covers at least one page of the multi-page latest answer session.)*

### `L = 8192` (`n = 75`)

| Method | `Substr` | **`SubNum`** | `F1` | `AllRec` | `j_rt` | `VRAM` |
|---|---:|---:|---:|---:|---:|---:|
| **`quest_hiertree` (K=16)** | **54.67%** | **61.33%** | **0.225** | 99.58% | 157.0 | 3612 |
| `quest_flat` (K=16) | 52.00% | 60.00% | 0.222 | 99.59% | 117.0 | 3512 |
| `mean_key` (K=16) | 53.33% | 58.67% | 0.211 | 99.54% | 117.0 | 3612 |
| `snapkv` (K=16) | 49.33% | 58.67% | 0.209 | 95.82% | 117.0 | 3612 |
| `quest_decode` (K=8 / 16) | 49.33 / 49.33% | 58.67 / 57.33% | 0.205 / 0.215 | 98.48 / 99.31% | 117.0 | 3512 |
| `full_kv` (100% KV) | 48.00% | 56.00% | 0.206 | 99.67% | 117.0 | 3512 |
| `quest_hiertree` (K=4 / 8) | 26.67 / 44.00% | 30.67 / 53.33% | 0.154 / 0.194 | 98.20 / 99.16% | **72.0 / 104.0** | 3612 |
| `quest_flat` (K=4 / 8) | 28.00 / 41.33% | 36.00 / 48.00% | 0.138 / 0.190 | 98.02 / 99.07% | 117.0 | 3512 |
| `snapkv` (K=4 / 8) | 46.67 / 49.33% | 56.00 / 57.33% | 0.201 / 0.209 | 83.40 / 90.90% | 117.0 | 3612 |
| `streaming_llm` (K=0) | 9.33% | 9.33% | 0.092 | 0.00% | 0.0 | 3512 |

### `L = 16384` (`n = 78`)

| Method | `Substr` | **`SubNum`** | `F1` | `AllRec` | **`j_rt`** | `VRAM` |
|---|---:|---:|---:|---:|---:|---:|
| **`snapkv` (K=16)** | **57.69%** | **65.38%** | **0.237** | 94.08% | 245.0 | 4294 |
| `snapkv` (K=4 / 8) | 48.72 / 53.85% | 56.41 / 62.82% | 0.221 / 0.230 | 82.01 / 89.68% | 245.0 | 4294 |
| `full_kv` (100% KV) | 52.56% | 60.26% | 0.237 | 99.68% | 245.0 | 3869 |
| `quest_decode` (K=4 / 8 / 16) | 34.62 / 47.44 / 48.72% | 39.74 / 56.41 / 58.97% | 0.187 / 0.232 / 0.220 | 93.78 / 96.68 / 98.88% | 245.0 | 4294 |
| `mean_key` (K=4 / 8 / 16) | 28.21 / 37.18 / 51.28% | 30.77 / 41.03 / 56.41% | 0.178 / 0.184 / 0.239 | 96.57 / 98.28 / 99.35% | 245.0 | 3869 |
| **`quest_hiertree` (K=4 / 8 / 16)** | **14.10 / 30.77 / 46.15%** | **15.38 / 35.90 / 52.56%** | **0.097 / 0.181 / 0.210** | 96.21 / 98.52 / 99.35% | **83.9 / 146.0 / 210.0** | 4294 |
| `quest_flat` (K=4 / 8 / 16) | 11.54 / 29.49 / 42.31% | 12.82 / 35.90 / 50.00% | 0.092 / 0.154 / 0.220 | 94.72 / 97.94 / 99.29% | 245.0 | 4293 |
| `streaming_llm` (K=0) | 6.41% | 5.13% | 0.064 | 0.00% | 0.0 | 3869 |

---

## 3. Suite C — Real Public `NoLiMa` (`n = 100`, Balanced 5 Depths, ChatML, Zero-Training)

| Method | 4K **`ContCI`** | 4K `NeedleRec` | 4K `j_rt` | 16K **`ContCI`** | 16K `NeedleRec` | 16K `j_rt` |
|---|---:|---:|---:|---:|---:|---:|
| *`oracle_page` (K=1)* | ***21.00%*** (**4.2× `full_kv`**) | *80.00%* | *0.0* | ***12.00%*** (**12.0× `full_kv`**) | *100.00%* | *0.0* |
| `quest_flat` (K=4 / 8 / 16) | 4.00 / **10.00** / 5.00% | 80.00% | 51.0 | 2.00 / 3.00 / **6.00%** | 97 / 100 / 100% | 243.0 |
| `quest_hiertree` (K=4 / 8 / 16) | 4.00 / 7.00 / 5.00% | 80.00% | 48.7 / 68.0 / 68.0 | 1.00 / 3.00 / 5.00% | 97 / 100 / 100% | **84.0 / 144.9 / 208.6** |
| `quest_decode` (K=4 / 8 / 16) | 5.00 / 6.00 / 6.00% | 80.00% | 51.0 | 1.00 / 1.00 / 1.00% | 88 / 94 / 98% | 243.0 |
| `snapkv` (K=4 / 8 / 16) | 6.00 / 6.00 / 5.00% | 80.00% | 51.0 | 1.00 / 1.00 / 1.00% | 90 / 99 / 100% | 243.0 |
| `mean_key` (K=4 / 8 / 16) | 5.00 / 5.00 / 4.00% | 80.00% | 51.0 | 0.00 / 0.00 / 0.00% | 99 / 100 / 100% | 243.0 |
| `full_kv` (100% KV) | 5.00% | 80.00% | 51.0 | 1.00% | 100.00% | 243.0 |
| `streaming_llm` (K=0) | 4.00% | 0.00% | 0.0 | 0.00% | 0.00% | 0.0 |

---

## 4. Saved `R6-v4` Checkpoints (`12 / 12` Converged, `test` split, `n=64` pairs)

| Arm | 4K `paired_route_acc` | 16K `paired_route_acc` | `j_rt` (4K / 16K) | `sw16` (seeds) |
|---|---:|---:|---:|---|
| **`b1_symtree`** (`3/3`) | **100.00±0.00%** | **98.96±0.74%** | **16 / 16** (**15.4×**) | 100.0% / 98.4% / 100.0% |
| **`m4_vanilla`** (Poincaré, `3/3`) | **99.48±0.74%** | **95.83±3.21%** | **20 / 20** (**12.3×**) | 93.8% / 100.0% / 98.4% |
| `b0_flat` (single-layer `ReMapKV`, `3/3`) | 98.44±1.28% | 94.27±4.48% | 54 / 246 | 89.1% / 93.8% / 100.0% |
| `m4_hegel` (Poincaré + wormholes, `3/3`) | 97.40±2.66% | 91.15±5.75% | **28 / 28** (**8.8×**) | 93.8% / 95.3% / 98.4% |

---

## 5. Honest Positioning & Key Takeaways

1. **Dynamic belief revision (`R6-Evicted` / `R6-Retained`)**: Every zero-training static KV router (`Quest-Flat`, `Quest-Decode`, `Quest-HierTree`, `SnapKV`, `Mean-Key` — even at `K=8`) and even `Full KV` collapse to **`0.00%` paired exact** on `R6-Evicted` (both 4K and 16K), because static key/envelope matching cannot track counterfactual binding updates. In sharp contrast, **all three hierarchical MEIS routers converge `3/3`** (`b1_symtree 100%/97.9%`, `m4_vanilla 99.5%/96.9%`, `m4_hegel 96.9%/90.6%`) and **match `Oracle-Page` on real end-to-end frozen `Qwen2.5-1.5B-Instruct` 4-digit generation** (`87.5%/31.8%` evicted, `89.1%/36.5%` retained) at **`8.8–15.4×` narrower routing width (`j_rt = 16–28` vs `246`)**.
2. **Real public benchmarks without training (`LongMemEval-KU`, `NoLiMa`)**:
   - **Distractor-filtering gain**: On `NoLiMa`, single-page `oracle_page (K=1)` achieves **`21.0%` (4K)** and **`12.0%` (16K)** vs `full_kv` **`5.0% / 1.0%` (`4.2× / 12.0×`)**, directly confirming precise sparse KV routing helps even on real non-literal retrieval!
   - **Training-free hierarchical Quest (`quest_hiertree`)**: Beats `quest_flat` at **every `K ∈ {4, 8, 16}`** on `LongMemEval-KU 16K` with **`1.17–2.92×` narrower `j_rt` (`83.9–210.0` vs `245.0`)**, and hits best overall 8K score (`61.33%` vs `full_kv 56.00%`, `snapkv 58.67%`).
   - **Honest baseline credit**: On `LongMemEval-KU 16K` (where there is no evicted directive and the full question acts as a static observation window), **`snapkv (K=16)`** is the strongest zero-training baseline (**`57.69% / 65.38%`** vs `full_kv 52.56% / 60.26%`).
3. **Training-vs-Zero-Shot & Hardware Limitations**:
   - `KVBindHier` + MEIS currently requires task-structure supervision (`split="train"`) for `R6`; it was NOT evaluated zero-shot on `LongMemEval-KU` / `NoLiMa` (where the training-free `quest_hiertree` ablation was tested instead). Applying learned `KVBindHier` directly to open-domain multi-session chat updates is a clear next step.
   - `ms/tok`* reflects heterogeneous cluster placement (RTX 3080 Ti vs RTX 2080 vs RTX 2080 Ti); logical routing width `j_rt` is the hardware-independent metric.
   - On `R6 16K`, even `oracle_page (K=1)` drops from `87.5% -> 31.25%` paired (`92.2% -> 56.2%` mean) because raw frozen `Qwen2.5-1.5B-Instruct` degrades at ~15K RoPE distance — the router is NOT the bottleneck (`98–100%` route accuracy at 16K). On `R6-Retained 16K`, `b1_symtree` (`36.46±2.66%`) sits slightly above single-run `oracle_page` (`32.81%`) within seed/reader variance.
