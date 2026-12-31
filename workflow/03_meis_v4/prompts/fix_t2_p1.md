# Neon Surgical Fix Prompt — Track 2 P1 Polish (Multi-Query Guard, Int64 Validation, Provenance, Per-Method VRAM & Realistic RoPE Test)

You are polishing **MEIS v4 Track 2** inside `/home/erzhu419/mine_code/MEIS/.meis_v4_wt_t2` (branch `v4/track2-systems`).
Respond strictly in **English**.

## Hard File Whitelist
- **ONLY edit these 4 files**:
  1. `hegelkv/v4/track2_recompress.py`
  2. `hegelkv/v4/track2_triton_offload.py`
  3. `hegelkv/v4/run_track2.py`
  4. `hegelkv/tests/test_v4_track2.py`
- NEVER modify any other file.

## Required Fixes (Tier-L P1-6, P1-7, P1-8, P1-9 + P2)
1. **P1-7 — Causal Guard on Multi-Query Decode**:
   - In `triton_paged_gqa_decode` and `pytorch_paged_gqa_decode`, raise `ValueError` if `q.size(2) != 1` (single-query decode only — prevents accidental future-token exposure on multi-query online tails!).
   - Validate `page_slots` bounds **BEFORE** casting `int64 -> int32` (preventing `2^32` wraparound to slot `0`! P2).
   - Remove silent `nan_to_num` in `pytorch_paged_gqa_decode`; explicitly handle all-masked rows with zero output instead while surfacing unexpected NaN/Inf scores! (P2)
2. **P1-9 — Clean Per-Method Peak VRAM Accounting**:
   - Inside `RecompressedSparseQwenEngine.generate_recompressed()` (and `run_track2.py` per method/policy loop), `torch.cuda.synchronize()` and `torch.cuda.reset_peak_memory_stats()` cleanly so each method/policy reports its own uncontaminated `decode_peak_vram_mb` (plus `prefill_alloc_mb` separately!).
3. **P1-8 — Strict Saved-Route Provenance**:
   - In `run_track2.py:_load_routes()`, require explicit top-level `split`, `seed`, and per-row prefix/question digest fields matching the evaluated items (reject missing metadata unless caller explicitly passes `--allow-unverified-routes`).
   - Enforce `top_k` cap cleanly on forced-page methods (or explicitly error if `top_k == 0` with non-empty forced pages, logging `effective_top_k`). (P2)
4. **P1-6 — Realistic Qwen2 RoPE Test (`theta=1e6, D=128`)**:
   - Keep `rotate_keys_delta` mathematically clean (optionally use FP64 cos/sin internally when `k_rope.dtype == float32` and `|delta_pos| > 1024` so FP32 phase error drops dramatically below `1e-4`!), and add a realistic Qwen2 (`theta=1e6, D=128, pos=15744..15807 -> 64..127`) test explicitly verifying accurate bounds (`< 1e-4` FP32 with FP64 angle comp, `< 0.05` BF16 irreversible cache quantization documented clearly!).

## Verification Before Finishing
1. Run `pytest -q hegelkv/tests/test_v4_track2.py` — ALL tests must pass (CUDA/Triton tests run if available, else note clearly).
2. Commit ONLY the 4 whitelisted files on `v4/track2-systems` with message `v4(track2): enforce Q==1 decode guard, int64 slot check, VRAM reset, and route provenance`.
