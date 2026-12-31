# Neon Surgical Upgrade Prompt — Track 2 v2 (`recomp_reprefill_selected` + Split-K FlashDecoding + Fast Low-Overhead Tree Routing)

You are upgrading **MEIS v4 Track 2** inside `/home/erzhu419/mine_code/MEIS/.meis_v4_wt_t2` (branch `v4/track2-systems`).
Respond strictly in **English**.

## Hard File Whitelist
- **ONLY edit these 4 files**:
  1. `hegelkv/v4/track2_recompress.py`
  2. `hegelkv/v4/track2_triton_offload.py`
  3. `hegelkv/v4/run_track2.py`
  4. `hegelkv/tests/test_v4_track2.py`
- NEVER modify any other file.

## Empirical Motivation (From Live Canary on `jtl110gpu` RTX 3080 Ti)
1. **Track 2A (`R6-Evicted 16K, Qwen2.5-1.5B, n=8 pairs, oracle_page`)**:
   - `baseline_physical_pos`: `mean_exact = 0.5000` (`gp >= 71`: `0/7`!)
   - `recomp_contiguous_all`: `mean_exact = 0.3750` (`-12.5 pp`)
   - `recomp_remote_pack_to_tail`: `mean_exact = 0.5625` (`+6.25 pp`, still `0/7` on `gp >= 71`!)
   - Diagnosis: decode-only RoPE shifting cannot undo **prefill contextualization dilution** that already polluted remote pages' `V` and deep `K` vectors! We need a constant-$O(K\cdot P + W)$ **compact re-prefill** policy to cleanly separate prefill dilution from decode RoPE distance!
2. **Track 2B (`qwen1.5b, 64K, BF16, K=8`)**:
   - `triton_sparse_cpu_offload_90`: **`203.7 MiB`** peak GPU VRAM vs `1809 MiB` dense (**`8.9×` cut**), PCIe only **`1.07 ms`**!
   - `triton_sparse_gpu`: `attn_ms` cut `13.59 -> 4.25 ms` (**`3.2×`** vs eager; **`5.1×`** at 16K), BUT **`route_ms = 22.3 ms`** dominates `total_ms = 26.9 ms` due to Python loop overhead across 28 layers!

## Required Upgrades (Keep ALL Existing Safety Guards & Passing Tests!)

### 1. Track 2A — Add `"recomp_reprefill_selected"` to `POLICIES` (`track2_recompress.py` & `run_track2.py`)
- Keep all 3 existing policies (`baseline_physical_pos`, `recomp_contiguous_all`, `recomp_remote_pack_to_tail`, `recomp_head_adaptive`) intact.
- Add `"recomp_reprefill_selected"`:
  - Accepts optional `prefix_ids: _Ids | None = None` on `generate_recompressed(...)` and `forward_logits_recompressed(...)` (raises `ValueError` if missing when `policy == "recomp_reprefill_selected"`).
  - **NEVER mutates `prefix_state`!** (`prefix_digest(state)` stays bitwise identical!).
  - **Route extraction (clean, strictly causal, zero target leakage)**:
    - For `forced_pages` / `oracle_page` / saved routes: use the exact filtered/deduplicated/capped `top_k` pages from `forced_pages` (sorted strictly chronologically in physical order, excluding `state.excluded_pages`).
    - For per-head dynamic methods (`snapkv`, `quest_hiertree`): run the frozen selector once on the original `prefix_state` + `question_ids` (using `engine.forward_logits` or a clean lightweight routing pass on `state` WITHOUT touching targets!), take the **union of selected pages across heads**, rank by vote frequency across `(layer, head)` (breaking ties chronologically), cap at `min(top_k * 2, len(union))` (or exact `top_k` if specified via `reprefill_page_cap`), and sort strictly in chronological physical order!
    - For `streaming_llm`: empty remote page set (sink + local window only).
  - **Compact Token Assembly**:
    - Concatenate raw token IDs from `prefix_ids`:
      `compact_ids = [prefix_ids[0 : sink_len]] + [prefix_ids[p*P : (p+1)*P] for p in selected_pages] + [prefix_ids[n_remote*P : prefix_len]]`
      (deduplicating any overlapping boundary indices safely!).
    - Note: if `selected_pages` contains any page inside `excluded_pages`, raise `ValueError` (never leak excluded tokens!).
  - **Compact Re-Prefill & Greedy Decode**:
    - Run `compact_state = engine.prefill_prefix(compact_ids)` (using a fresh `SparseQwenEngine` call with `local_window=len(compact_ids)` so nothing inside the compact prefix is evicted!) — ONLY `~640` tokens for `K=1` or `~1,600` tokens for `K=16`, constant $O(K\cdot P + W)$ independent of `L`!
    - Run greedy decode / logits on `compact_state` with `method="full_kv"`!
    - Return exact compatible result dict plus: `reprefill_ms`, `compact_prefix_len`, `selected_pages_union`, `max_abs_pos`, `max_rel_pos`, `prefill_alloc_mb`, `decode_peak_vram_mb` (properly synchronized & reset!).
  - Update `run_track2.py` to pass `prefix_ids=item.prefix_ids` and allow `--policies ... recomp_reprefill_selected` on `r6_evicted`, `r6_retained`, `longmemeval_ku`, and `nolima` (and emit `mean_reprefill_ms` and `mean_compact_prefix_len` in `summary`).

### 2. Track 2B — Split-K FlashDecoding + Fast Low-Overhead / CUDA-Graph Tree Routing (`track2_triton_offload.py`)
1. **Split-K FlashDecoding in `triton_paged_gqa_decode`**:
   - Add a Split-K Triton kernel `_paged_decode_splitk` + lightweight fused FP32 reduction (or second tiny Triton kernel `_paged_decode_reduce`) splitting the KV blocks (`fixed + K*P` tokens) across `num_splits = 4` (or `8` when total KV tokens `>= 1024`; auto-chosen cleanly, `1` for tiny `L`!) thread blocks per query head so `grid = (H_q, num_splits)` launches `48–128` blocks saturating RTX 3080 Ti's 80 SMs!
   - Keep **ALL** existing safety guards: `Q == 1`, `int64` full-width bounds check (zero wraparound for `1 << 32`!), `-1` masking, zero NaN on empty rows, AND exact parity (`< 1e-4` FP32, `< 5e-3` BF16 vs `pytorch_paged_gqa_decode`!).
2. **Crush `route_ms` (`22.8 ms -> < 4 ms`) with Zero Cheating**:
   - Eliminate per-call `torch.arange` / tensor allocations inside `triton_hiertree_beam_route` (cache offsets and index templates keyed by `(device, fanout, n_nodes)`!).
   - Add `track_count: bool = False` fast path (skipping GPU->scalar `count += ...` sync/reductions during timed decode; keep `track_count=True` default so existing parity tests match `_beam_search` identically!).
   - Use **pre-allocated scratch score buffers** across levels (avoiding repeated allocator calls across 28–36 layers × 4 levels!).
   - Add **CUDA-Graph capture** for the GPU-resident full-model decode step (`triton_sparse_gpu`: capture ALL 28/36 layers' `triton_hiertree_beam_route` + `triton_paged_gqa_decode` with static `q` copied in before `graph.replay()`, verifying output parity against eager Triton!) AND a **CUDA-Graph-captured routing pass** (`route_graph.replay()`) for `triton_sparse_cpu_offload` (followed by real async pinned-CPU LRU miss copy + real Triton decode kernel!).
   - Keep **100% honest timing & PCIe accounting**: CUDA events/sync around the full step, real `non_blocking=True` H2D copy on every cache miss, real `0% / 75% / 90%` hit rates. Record `use_cuda_graph: bool` in each benchmark row.

### 3. Tests (`hegelkv/tests/test_v4_track2.py`)
Keep ALL 45 existing tests passing AND add:
1. `test_reprefill_selected_immutable_and_chronological`: verifies `prefix_digest(state)` bitwise identical, exact chronological token slice assembly (excluding duplicates/excluded pages), compact length matches expected `sink + K*P + tail`, and `forced_pages` + `snapkv` + `quest_hiertree` all work.
2. `test_reprefill_missing_prefix_raises`: verifies `ValueError` when `prefix_ids=None`.
3. `test_splitk_decode_parity_and_guards` *(CUDA+Triton)*: verifies `num_splits in (1, 4, 8)` parity `< 1e-4` FP32 / `< 5e-3` BF16 on `12/2/128` & `16/2/128`, plus `Q!=1` and `1<<32` guards.
4. `test_cuda_graph_gpu_decode_parity` *(CUDA+Triton)*: verifies CUDA-Graph-captured multi-layer `triton_sparse_gpu` output matches eager Triton tightly (`< 1e-3` BF16 / exact FP32).

## Verification Before Finishing
1. Run `pytest -q hegelkv/tests/test_v4_track2.py` — ALL tests must pass (CUDA + Triton tests must run cleanly if available!).
2. Commit ONLY the 4 whitelisted files on `v4/track2-systems` with message `v4(track2): add recomp_reprefill_selected, Split-K FlashDecoding, and CUDA-Graph tree routing`.
3. Print concise summary of test results and commit SHA.
