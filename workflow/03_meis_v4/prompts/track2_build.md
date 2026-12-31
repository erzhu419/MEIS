# Neon Surgical Harness Prompt — MEIS v4 Track 2 (Selected-Page RoPE Recompression + `64K-256K` Triton Sparse Tree + Async CPU Cold-Page Offload)

You are implementing **MEIS v4 Track 2** on branch `v4/track2-systems` inside the isolated git worktree `/home/erzhu419/mine_code/MEIS/.meis_v4_wt_t2`.
Respond strictly in **English**. Write clean, minimal, well-typed PyTorch + Triton code with concise English comments/docstrings.

## Hard File Whitelist & Frozen Boundaries
- **ONLY create/edit these 4 files**:
  1. `hegelkv/v4/track2_recompress.py`
  2. `hegelkv/v4/track2_triton_offload.py`
  3. `hegelkv/v4/run_track2.py`
  4. `hegelkv/tests/test_v4_track2.py`
- **NEVER modify ANY other file** (especially `remapkv/`, `paper*/`, `phase*/`, `hegelkv/interface.py`, `hegelkv/__init__.py`, `hegelkv/modules/`, `hegelkv/quotient/`, `hegelkv/sota_bench/`, `hegelkv/executor.py`, `hegelkv/train_eval.py`, `hegelkv/r6_qwen_adapter.py`). Import frozen helpers read-only.

## First: Inspect Existing Frozen Code (Read-Only)
Before coding, inspect:
- `hegelkv/sota_bench/sparse_qwen.py` (`SparseQwenEngine`, `PrefixState`, `PrefixLayer`, `QuestTree`, `build_quest_hiertree`, `search_quest_hiertree`, `quest_envelope_scores`, `prefix_digest`, `_online_attention`, `_Online`)
- `hegelkv/sota_bench/benchmarks.py` or other files in `hegelkv/sota_bench/` (to see exact `R6-Evicted`, `R6-Retained`, `LongMemEval-KU`, and `NoLiMa` evaluation loaders & data paths!)
- `hegelkv/tests/test_sota_bench.py`

## What To Build

### 1. Part 2A — `hegelkv/v4/track2_recompress.py` (Zero-Training Selected-Page RoPE Position Recompression)
**Core scientific goal**: Frozen `Qwen2.5-1.5B-Instruct` hits `98.96%-100%` gold-page recall on `R6-Evicted 16K`, yet end-to-end 4-digit generation collapses `87.5% (4K) -> 32.8% (16K)` (`94.4%` digit-4 errors at `page >= 108`) purely because of physical RoPE distance degradation. We test whether exact relative RoPE delta shift `R(p_new - p_old)` packing selected pages contiguously rescues `16K` generation **with ZERO retraining and ZERO mutation of `PrefixState`**.

Implement:
1. **`rotate_half(x)` and `rotate_keys_delta(k_rope, delta_pos, inv_freq)`**:
   - Exact Qwen2 RoPE convention: `apply_rotary_pos_emb` applies `x * cos + rotate_half(x) * sin`, where `rotate_half([x1, x2]) = [-x2, x1]`.
   - Because RoPE is an SO(2) planar rotation per pair `(i, i + D//2)`, shifting a key already rotated by `p_old` to target position `p_new` is EXACTLY applying RoPE with angle `(p_new - p_old) * inv_freq` (compute `cos_d, sin_d` in **FP32** and cast output back to `k_rope.dtype`!).
   - Also support `delta_pos` broadcast per-(head, page) or per-token safely, including negative `delta_pos` (backward shift).
2. **Three Zero-Training Position Recompression Policies** (`policy: Literal["baseline_physical_pos", "recomp_contiguous_all", "recomp_remote_pack_to_tail", "recomp_head_adaptive"]`):
   - **Never mutate `prefix_state.layers[i].k` or `.v`!** Copy/transform only the small selected remote + fixed slices during online attention.
   - `baseline_physical_pos`: exact physical positions matching `SparseQwenEngine`.
   - `recomp_contiguous_all` (shared-page policies like `forced_pages` / `oracle_page` / `b1_symtree` / `m4_vanilla`):
     - Sink tokens `[0 .. sink_len-1]`: stay at `[0 .. sink_len-1]` (`delta=0`).
     - Selected remote pages (deduplicated, sorted strictly in chronological physical order): assigned contiguous positions `[sink_len .. sink_len + K*P - 1]`. Each selected page `b` shifts its cached `k_rope` by `delta_b = p_new_start(b) - p_old_start(b)`!
     - Local window / tail tokens (sorted chronologically): assigned `[sink_len + K*P .. sink_len + K*P + W - 1]`, shifted by exact `delta_local`.
     - Question + generated decode tokens: assigned contiguous positions starting at `sink_len + K*P + W`!
   - `recomp_remote_pack_to_tail`:
     - Keeps `local_window` and `question` at a compact anchor (`local_start` = `sink_len + K*P` OR keep `local_window` + `question` unshifted at `p_orig` and shift ONLY selected remote pages immediately ahead of `local_start` so `delta_local == 0` and `delta_q == 0`!). Specifically implement **zero-shift tail**: `delta_local = 0`, `delta_q = 0`, and pack selected remote pages chronologically right before `local_start` at `[local_start - K*P .. local_start - 1]` (or `[0 ..]` if `local_start < K*P`). Wait: think about Qwen2's 16K RoPE failure — if `local_window` + `question` stay at `p_orig = 16000` while remote pages move to `15500`, the *relative* distance `(q_pos - k_pos)` is **identical** to contiguous `< 1000`! (Because RoPE attention scores depend strictly on `p_q - p_k`!) AND keeping `sink` shifted to `local_start - K*P - sink_len` (or leaving sink at `0` for ablation) cleanly separates **"relative distance shrink"** vs **"absolute position shrink"**! Document this exact insight clearly.
   - `recomp_head_adaptive` (for per-head distinct selected pages like `snapkv K=16`, `quest_hiertree K=16`):
     - For each query head `h` (with its own selected `K` unique remote pages sorted chronologically in physical order), compute per-(head, page) contiguous target positions `[sink_len .. sink_len + K*P - 1]`, shifting ONLY the gathered selected remote keys per head; shift `local_window` and `question` to contiguous positions right after `sink_len + K*P` (handling edge cases where a head has `< K` valid pages safely!).
   - **`RecompressedSparseQwenEngine`**: Clean wrapper class taking a frozen `SparseQwenEngine` (do NOT modify `SparseQwenEngine`!), providing `generate_recompressed(...)` and `forward_logits_recompressed(...)` returning exact `GenerationResult`-compatible dicts plus `max_rel_pos`, `max_abs_pos`, `recomp_ms`, and `decode_ms_per_tok`.

### 2. Part 2B — `hegelkv/v4/track2_triton_offload.py` (`64K-256K` Triton Fused Sparse-Tree Kernels + Async CPU Pinned Cold-Page Offload)
Gracefully handle environments without Triton (import guard raising a clear error on GPU Triton calls only, so pure-PyTorch Track 2A tests still run anywhere). On Ampere RTX 3080 Ti (`sm_86`) and modern CUDA GPUs, Triton MUST run cleanly with zero register/shared-mem crashes!

1. **Triton Kernel 1: `triton_paged_gqa_decode`**:
   - Fused decode attention kernel for single-token / small-Q GQA decode (`[1, H_q, 1, D]`, supporting `H_q=12, H_kv=2, D=128` Qwen-1.5B and `H_q=16, H_kv=2, D=128` Qwen-3B, arbitrary `H_q % H_kv == 0`, `D in {64, 128}`).
   - Inputs:
     - `q`: `[H_q, D]` (BF16/FP16/FP32)
     - `k_fixed`, `v_fixed`: `[H_kv, N_fixed, D]` (sink + local window + online tail, e.g. `576-640` tokens)
     - `k_remote_cache`, `v_remote_cache`: `[H_kv, N_slots, P, D]` (page table buffer: either full GPU cache OR the bounded GPU hot-page LRU cache!)
     - `page_slots`: `[H_q, K]` int32 slot indices into `k_remote_cache` (`-1` masked out safely!)
   - Uses **online softmax (safe running `m_i, l_i, acc`)** over both `k_fixed` and the gathered `K` remote pages in one fused kernel — **ZERO materialized `[H_q, L]` attention matrix**! Keep accumulation in FP32 and cast output back to `q.dtype`.
   - Use safe tile sizes (`BLOCK_N=64` or `32`, `num_warps=4`, tuned for `RTX 3080 Ti` 100 KB shared memory so there are zero shared-memory/register spills!). Also provide an exact FP32/PyTorch fallback helper for reference parity testing.

2. **Triton Kernel 2: `triton_hiertree_beam_route`**:
   - Fused Triton Quest envelope scorer kernel `triton_quest_envelope_candidates(q, k_min, k_max, cand_idx, out_scores)` that evaluates `[H_q, M]` candidate nodes from `[H_kv, N_nodes, D]` `k_min/k_max` envelopes in one kernel (ZERO materialized `[H_q, M, D]` broadcast tensor!), orchestrated top-down across the 4-ary `QuestTree` levels for `L ∈ {16K, 32K, 64K, 128K, 256K}` (`P = 256 .. 4096` pages!).
   - Must match `hegelkv.sota_bench.sparse_qwen._beam_search` selected pages and node counts identically (up to exact FP32 ties).

3. **Async Pinned-CPU Cold-Storage KV Manager: `OffloadedPagedKVStore`**:
   - Models a **real full-layer LLM KV store** (`n_layers=28, H_kv=2, D=128` for Qwen2.5-1.5B; `n_layers=36, H_kv=2, D=128` for Qwen2.5-3B; `BF16`, `page_size=64`).
   - **GPU HBM holds ONLY**:
     1. Hierarchical routing metadata (`k_min/k_max` per layer, compact FP16/BF16 or FP32 — report exact MB!),
     2. Sink + local sliding window (`fixed_tokens = 576`),
     3. Bounded GPU LRU hot-page cache (`hot_cache_slots`, e.g., `64` pages/layer -> only a few MB even at `256K` tokens!).
   - **Pinned Host RAM (`pin_memory=True`) holds ALL historical remote leaf KV pages** (`n_layers × n_pages × 2 × H_kv × P × D`). Note: verify size fits comfortably in host RAM (`256K` Qwen-3B BF16 = `36 * 4096 * 2 * 2 * 64 * 128 * 2 B` ≈ `9.6 GB` — tiny on `jtl110gpu`'s 503 GB RAM! Even `256K` Qwen-1.5B ≈ `7.5 GB`!).
   - **Per-layer LRU Cache + Dedicated CUDA Transfer Stream (`torch.cuda.Stream`)**:
     - On `fetch_pages(layer_idx, page_ids_unique)`: checks GPU LRU slot table; hits return immediately with **0 PCIe bytes**; misses evict least-recently-used slots (never evicting pages needed in the current step!), copy ONLY missed pages from pinned host RAM via `non_blocking=True` on the transfer stream, record/wait CUDA event before Triton kernel consumes them!
     - Track exact: `lru_hits`, `lru_misses`, `pcie_bytes`, `pcie_ms`, `route_ms`, `attn_ms`, `total_ms`, `gpu_alloc_mb`, `gpu_peak_mb`, `host_ram_mb`.
   - **Systems Benchmark Suite (`benchmark_systems`)**:
     - Compares across `L ∈ {16K, 32K, 64K, 128K, 256K}`, `K ∈ {4, 8, 16}`, shapes `qwen1.5b` (28L) and `qwen3b` (36L):
       1. `dense_sdpa` (GPU-resident full KV — catches OOM gracefully and records `"status": "OOM"`!),
       2. `pytorch_eager_sparse` (GPU-resident gather matching `sparse_qwen.py` — catches OOM gracefully!),
       3. `triton_sparse_gpu` (GPU-resident Triton tree + fused decode — catches OOM gracefully!),
       4. `triton_sparse_cpu_offload_cold` (LRU hit rate forced `0%` worst-case PCIe streaming — flush/disjoint page sequences!),
       5. `triton_sparse_cpu_offload_75` (~`75%` temporal locality LRU hit rate — realistic multi-token decode!),
       6. `triton_sparse_cpu_offload_90` (~`90%` temporal locality LRU hit rate!).
     - Important: simulate **realistic multi-step decode** (`warmup=5`, `steps=20`) measuring per-token end-to-end latency across **ALL layers** (`28` or `36` layers) with proper `torch.cuda.synchronize()` timing!

### 3. `hegelkv/v4/run_track2.py`
Clean standalone CLI runner:
- `--part {recompress, systems, both}`
- For **`--part recompress`**:
  - `--suite {r6_evicted, r6_retained, longmemeval_ku, nolima, all}`
  - `--model-path` (local Qwen2.5-1.5B or 3B dir), `--model-tag {qwen1.5b, qwen3b}`
  - `--eval-lens` (e.g. `4096 16384` for R6/NoLiMa, `8192 16384` for KU), `--eval-pairs` (`n=64` for R6, `n=100` for NoLiMa, full `75/78` for KU)
  - `--policies` (subset of `baseline_physical_pos`, `recomp_contiguous_all`, `recomp_remote_pack_to_tail`, `recomp_head_adaptive`)
  - `--methods` (e.g. `oracle_page`, `snapkv`, `quest_hiertree`, or optional `--saved-routes-json` for frozen `b1_symtree`/`m4_vanilla` R6 routes!)
  - `--top-k`, `--data-dir` (reusing exact loaders from `hegelkv/sota_bench/`!)
  - `--output-json` (atomic JSON, `allow_nan=False`)
- For **`--part systems`**:
  - `--shapes {qwen1.5b, qwen3b}` (one or more)
  - `--lengths 16384 32768 65536 131072 262144`
  - `--top-ks 4 8 16`
  - `--hot-slots 64`, `--warmup 5`, `--steps 20`
  - `--dtype bf16`
  - `--output-json` (atomic JSON, `allow_nan=False`)

### 4. `hegelkv/tests/test_v4_track2.py`
Thorough pytest suite:
1. `test_rope_delta_rotation_exact`: Verify `rotate_keys_delta(RoPE(k, p_old), p_new - p_old)` matches `RoPE(k, p_new)` across positive & negative shifts with max abs err `< 1e-5` (FP32) and `< 1e-2` (BF16).
2. `test_prefix_state_digest_immutable`: Verify `prefix_digest(state)` is bitwise identical before and after `generate_recompressed()` across all 3 recompression policies (using a tiny mock Qwen2 model).
3. `test_recompress_contiguous_vs_tail_positions`: Verify exact relative position gaps `(p_q - p_k)` for sink, remote pages, local window, and question tokens under all 3 policies (including `< K` valid pages edge case).
4. `test_triton_paged_gqa_decode_parity` *(CUDA + Triton)*: Verify max abs error `< 1e-4` (FP32) and `< 5e-3` (BF16) vs exact PyTorch reference across Qwen-1.5B (`12/2/128`) and Qwen-3B (`16/2/128`) shapes, including `-1` masked page slots!
5. `test_triton_hiertree_beam_parity` *(CUDA + Triton)*: Verify identical selected pages and node counts vs `hegelkv.sota_bench.sparse_qwen._beam_search` across `P=64..1024`.
6. `test_offloaded_kv_store_exact_and_lru` *(CUDA)*: Verify fetched CPU-offloaded KV tensors are bitwise identical to original GPU tensors, LRU hit/miss/PCIe-byte counters match exact simulation trace, and zero eviction corruption occurs!

## Verification Before Finishing
1. Run `pytest -q hegelkv/tests/test_v4_track2.py` (CPU tests must pass; Triton/CUDA tests may skip cleanly if WSL laptop lacks Triton or run on CUDA if available — note explicitly which executed!).
2. Confirm `git status --short` shows ONLY the 4 whitelisted files.
3. Commit cleanly on `v4/track2-systems` with message `v4(track2): add RoPE position recompression, Triton sparse-tree kernels, and CPU cold-page offload`.
4. Print a concise summary of files created, test results, and commit SHA.
