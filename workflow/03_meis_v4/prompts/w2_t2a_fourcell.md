# Neon Surgical Harness Prompt — Track 2A Four-Cell Causal Reconstruction Upgrade (Cell C)

Respond strictly in **English**.

## Mission
Implement the decisive **Cell C (`recomp_reprefill_physical_pos`)** from ChatGPT Web Turn 9 (`workflow/03_meis_v4/04_web_turn9_reply.md` §1A Upgrade A1) to cleanly separate **contextual representation reconstruction** from **position-coordinate compaction** on the exact same selected token set:

| Cell | Policy name | Prefix representations | Position coordinates |
|---|---|---|---|
| **A** | `baseline_physical_pos` | Original diluted KV | Original physical |
| **B** | `recomp_contiguous_all` | Original diluted KV (RoPE-shifted) | Compact |
| **C** | `recomp_reprefill_physical_pos` (**NEW**) | Re-prefilled selected tokens | **Original physical** |
| **D** | `recomp_reprefill_selected` | Re-prefilled selected tokens | Compact |

## Strict File Whitelist (ZERO Edits Outside This List!)
- `hegelkv/v4/track2_recompress.py`
- `hegelkv/v4/run_track2.py`
- `hegelkv/tests/test_v4_track2.py`
- `workflow/03_meis_v4/reports/upgrade_t2a_fourcell_report.md`

**FORBIDDEN**: Do NOT touch `hegelkv/sota_bench/`, `hegelkv/v4/track2_triton_offload.py`, `remapkv/`, `paper*/`, `phase*/`, `hegelkv/interface.py`, `hegelkv/__init__.py`, `hegelkv/modules/`, `hegelkv/quotient/`, `hegelkv/executor.py`, `hegelkv/train_eval.py`, `hegelkv/r6_qwen_adapter.py`, or any other Track file.

## Technical Specification
Inspect `hegelkv/v4/track2_recompress.py`, `hegelkv/v4/run_track2.py`, and `hegelkv/sota_bench/sparse_qwen.py` before coding.

1. Add `"recomp_reprefill_physical_pos"` to `Policy` / `POLICIES` in `hegelkv/v4/track2_recompress.py`.
2. Reuse the exact same page-selection & compact-token-gathering logic as `recomp_reprefill_selected` (`_reprefill_pages`, `_compact_prefix_ids`), **also returning the exact ordered original physical token indices `indices`** (`sink + selected remote pages + local tail`, strictly ascending).
3. For `recomp_reprefill_physical_pos` (**Cell C**):
   - Re-prefill those exact compact tokens through the frozen Qwen model **using `position_ids = indices` (their ORIGINAL physical positions, NOT `0..len(tokens)-1`!)** — build a clean v4 helper in `track2_recompress.py` calling `engine._forward` directly if `SparseQwenEngine.prefill_prefix` does not take explicit `position_ids` (do NOT modify `sparse_qwen.py`!).
   - Continue the online question & greedy decode starting at **`state.next_position`** (the original physical tail end position, identical to Cell A!), keeping the compact `PrefixState`'s `local_window = len(tokens)` so all reconstructed tokens remain visible with `full_kv`-equivalent attention support, identical to Cell D!
   - Preserve zero mutation of the caller's original `PrefixState`.
   - Record honest diagnostics: `reprefill_route_ms`, `reprefill_ms`, `compact_prefix_len`, `max_abs_pos`, `max_rel_pos` (confirming `max_abs_pos` matches Cell A's physical scale while `compact_prefix_len` matches Cell D's compact token count!).
4. Update `run_track2.py` so `mean_compact_prefix_len` is reported for BOTH `recomp_reprefill_selected` and `recomp_reprefill_physical_pos`, and all 4 policies run seamlessly on the exact same frozen `PrefixState` and selected pages.
5. Add focused CPU unit tests in `hegelkv/tests/test_v4_track2.py` (using the `tiny` Qwen2 test model):
   - Verify Cell C and Cell D select the exact same token IDs & `compact_prefix_len`.
   - Verify Cell C produces **genuinely reconstructed KV** (strictly differing from Cell A's original diluted KV on the selected remote tokens, AND differing from Cell D due to physical vs compact RoPE positions!).
   - Verify Cell C's `max_abs_pos` and `max_rel_pos` match Cell A's physical position range (NOT Cell D's compact range).
   - Verify Cell C leaves the original `PrefixState` bitwise unchanged.
   - Verify Cell C runs end-to-end through `run_track2.py` CLI (`--policies baseline_physical_pos recomp_contiguous_all recomp_reprefill_physical_pos recomp_reprefill_selected --model-path tiny --device cpu`).

## Verification & Delivery
1. Run `python3 -m pytest -q hegelkv/tests/test_v4_track2.py -k "not dtype1 and not locality_and_oom"` (or full CPU suite if no CUDA; report exact count passed/skipped).
2. Run a tiny CLI smoke of `run_track2.py` with all 4 policies (A/B/C/D) on `--model-path tiny --device cpu` verifying valid JSON with zero NaNs and exact position bounds.
3. Write `workflow/03_meis_v4/reports/upgrade_t2a_fourcell_report.md`.
4. Commit cleanly on `v4/track2-systems` (single English commit, NO checkpoints/logs). Do NOT push or merge.
