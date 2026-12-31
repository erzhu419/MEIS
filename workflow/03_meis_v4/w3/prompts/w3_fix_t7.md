# Wave 3 Cycle-1 Surgical Fix · Worker `w3_fix_t7` (P1-02..04 + P2-01/04 + Qwen2.5 Preflight + CUDA Tolerance)

Please work and respond strictly in **English**.

## Mission
Fix Track 7 findings P1-02, P1-03, P1-04, P2-01, P2-04, add the Qwen2.5 GPU preflight check from `workflow/03_meis_v4/w3/reports/01_tierL_wave3_audit.md`, and relax the 3 overly strict CUDA `rtol=0, atol=0` assertions in `hegelkv/tests/test_w3_geom_replay.py`.

## Exclusive File Ownership (DO NOT edit any other files!)
Edit ONLY:
1. `hegelkv/v4/w3/run_t7.py`
2. `hegelkv/v4/w3/runtime.py`
3. `hegelkv/tests/test_w3_geom_replay.py`
4. `hegelkv/tests/test_w3_serve_runtime.py`

## Hard Boundaries
- ZERO edits to `remapkv/`, `paper*/`, `phase*/`, `hegelkv/{interface.py,__init__.py,modules/,quotient/,sota_bench/,executor.py,train_eval.py,r6_qwen_adapter.py}`, or any other file outside the 4 listed above.
- Verify `git diff --name-only 744ff24 -- remapkv paper* phase* hegelkv/interface.py hegelkv/__init__.py hegelkv/modules hegelkv/quotient hegelkv/sota_bench hegelkv/executor.py hegelkv/train_eval.py hegelkv/r6_qwen_adapter.py` is empty before committing.

## Exact Fixes Required

1. **P1-02 (`runtime.py`, `run_t7.py`)**:
   - Currently token-level eviction (`sink_heavy_hitter_eviction`) gets `gold_page_recall_late = 1.0` when even a single non-answer token on the gold page survives!
   - Split recall cleanly using post-hoc evaluator-owned metadata into:
     - `touched_page_recall` (at least 1 surviving token on the gold page)
     - `full_page_recall` (all tokens of the gold page retained)
     - `answer_token_recall` (fraction of answer-bearing token positions retained, when known)
   - For token-level eviction (`sink_heavy_hitter_eviction`), `gold_page_recall_late` MUST reflect `full_page_recall` (NOT `touched_page_recall`) so partial eviction with zero answer tokens never reports `1.0`!
   - Add a regression test in `test_w3_serve_runtime.py` reproducing the Audit P1-02 case (only 3 non-answer tokens retained on gold page -> `touched=1.0`, `full=0.0`, `answer_token_recall=0.0`, `gold_page_recall_late=0.0`).

2. **P1-03 (`run_t7.py`)**:
   - Add CLI flag `--include-tail-swap` to `run_t7.py` (supported in `stage_crossed()` and `stage_replay()`).
   - When set on R6 suites, freeze the same original route, build physical `A` and physical `C` once, derive disjoint `remote_mask` and `tail_mask` over the packed survivors, and run all 4 physical-frame combinations via `swap_remote_tail_kv()` (`swap_orig_orig`, `swap_rebuilt_orig`, `swap_orig_rebuilt`, `swap_rebuilt_rebuilt`) using fresh online decode buffers and recording source flags + shared route hashes.
   - Add a CPU test in `test_w3_serve_runtime.py`.

3. **P1-04 (`run_t7.py`)**:
   - Add CLI flag `--stateful-evicted-control` for `stage_serving` on `r6_evicted`.
   - Capture an authorized causal directive state during visible ingestion (strictly before eviction!), evict the directive tokens from the visible archive, and evaluate `native_state`, `swapped_state` (swapped from the paired opposite world), and `stateless_control` on **identical post-eviction visible tokens** (verifying identical visible token hashes across all 3 arms!). Account for state storage bytes.
   - Add a CPU test in `test_w3_serve_runtime.py`.

4. **P2-01 (`run_t7.py`)**:
   - Pass realized prefix lengths `[len(c.ids) for c in cases]` (NOT nominal `c.length`) to `shuffled_budget_control`, and assert `Counter(zip(lengths, ks)) == Counter(zip(lengths, shuffled))`.

5. **P2-04 (`runtime.py`, `run_t7.py`)**:
   - Emit `process_peak_cpu_mb` explicitly documenting process-wide high-water mark (`ru_maxrss`), keeping `peak_cpu_mb` populated for backward `Trace` schema compatibility.

6. **Qwen2.5 GPU Compatibility Preflight (`run_t7.py`)**:
   - Add a concise preflight helper called once after loading a model (for non-dry-run stages): checks decoder-level `rotary_emb` accepting `(x, position_ids)`, per-attention `head_dim`, GQA divisibility (`num_attention_heads % num_key_value_heads == 0`), and `torch.cuda.is_bf16_supported()` when `--dtype bf16` on CUDA (failing loudly with an actionable error message if unsupported).

7. **CUDA 2-ULP Tolerance (`hegelkv/tests/test_w3_geom_replay.py`)**:
   - Remote `jtl311linux` CUDA pytest passed `147/150`; the ONLY 3 failures were `_exact(..., rtol=0, atol=0)` on cross-seqlen CUDA cuBLAS GEMM comparisons (`test_replay_from_pre_block_residual[4-2-C]`, `[36-18-C]`, and line 314 `full[0][0]` vs `original[0]` in `test_full_rebuild_discards_hidden_information_and_endpoint_recovers_a`) with actual max abs diff `2.38e-7 ~ 2.98e-7`!
   - Keep `rtol=0, atol=0` strictly on CPU AND on dropped-token invariance (`_exact(*full)` on same seqlen!), and allow `atol=1e-6, rtol=1e-6` when comparing cross-seqlen tensors on CUDA (`is_cuda`).

## Verification & Commit
1. Run `python3 -m pytest -q hegelkv/tests/test_w3_geom_replay.py hegelkv/tests/test_w3_serve_runtime.py` — MUST pass 100%.
2. Verify protected diff against `744ff24` is empty.
3. Commit ONLY the 4 owned files on branch `w3/fix-t7`. Do NOT merge or push.
