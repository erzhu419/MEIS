# Tier-L Static Read-Only Forensic Audit: `hegelkv/sota_bench`

Respond in **English**.

## Hard Constraints
- **READ-ONLY audit. DO NOT modify any files.**
- **NO local pytest, Python execution, training, or Qwen inference!** Only inspect code statically (`cat`, `rg`, `git diff`, etc.).

## Files to Audit (Exact Whitelist)
- `hegelkv/r6_qwen_adapter.py` (check `git diff -- hegelkv/r6_qwen_adapter.py`)
- `hegelkv/sota_bench/__init__.py`
- `hegelkv/sota_bench/sparse_qwen.py`
- `hegelkv/sota_bench/datasets.py`
- `hegelkv/sota_bench/metrics.py`
- `hegelkv/sota_bench/run_sota_eval.py`
- `hegelkv/tests/test_sota_bench.py`

## Audit Checklist (Flag P0 / P1 / P2 Clearly)
1. **Frozen-boundary integrity**: Confirm `git diff 6b63f81 -- remapkv/ hegelkv/interface.py hegelkv/__init__.py hegelkv/modules/` is empty (0 diff). Confirm `sparse_qwen.py` does NOT import `remapkv`.
2. **Quest mathematical & protocol fidelity (`arXiv:2406.10774`, official `mit-han-lab/Quest/evaluation/quest_attention.py`)**:
   - Layers `0, 1` dense by default for `quest_flat`, `quest_decode`, `quest_hiertree`, `mean_key`.
   - `quest_envelope_scores(q, k_min, k_max)` exact equivalence to official `sign / positive_query @ chunk_max_key` (up to positive `1/sqrt(D)` scaling).
   - `quest_decode` prefills `[prefix + question]` densely (`q_len > 1`), then applies Quest routing on `q_len == 1` decode steps.
   - GQA head grouping (`H_q=12, H_kv=2, per_group=6`) correctness, no shape bugs or wrong head mapping.
   - `quest_hiertree` admissibility (`parent score >= max(child score)`) and exact `j_rt` accounting (only real valid nodes counted, NOT padding).
3. **SnapKV & Mean-Key fidelity**:
   - `snapkv`: observation window over question tokens, `avg_pool1d` over prefix positions, sum per page, static top-K selected once, no future/online leakage, `page 0` & excluded pages masked.
   - `mean_key`: centroids over non-excluded tokens only, exact masking.
4. **Exclusion / Eviction & Anti-Leakage**:
   - `excluded_pages` strictly excluded from metadata (`k_min/k_max/mean_k/tree/snapkv`), rankings, AND attention logits across ALL layers (even dense layers `0, 1`, `full_kv`, `streaming_llm`, `forced_pages`).
   - Verify mutating excluded page K/V to `1e4` (or `-1e4`) yields exact zero diff in online logits (no `0 * inf` or `NaN` propagation!).
   - Verify `load_r6_items(..., evicted=True)` replaces `directive_page` with `neutral_page` AND sets `excluded_pages={directive_page}`, and `gold_answer`/`stale_answer`/`unrelated_answer` decoding matches `stage0a_benchmark.py` EXACTLY (no wrong-world swap between `reaffirm` and `revise`!).
   - Verify `load_longmemeval_ku_items` and `load_nolima_items` never leak gold answers or evidence flags into prompts, track exact token offsets / page IDs AFTER tokenization, and handle `"{CHAR}"` replacement properly.
5. **MEIS Checkpoint & Split Isolation**:
   - Verify `r6_qwen_adapter.py` `--save-ckpt` / `--load-ckpt` / `--eval-split` preserve 100% backwards compatibility when omitted, reject `--load-ckpt` with `--steps > 0`, and never train on `test` split.
   - Verify `run_sota_eval.py --method meis` passes ONLY the routed `Kind.LEAF` page into `forced_pages` (`dense_early_layers=0`), correctly checks `reaffirm` vs `revise` world order, and records true `joint_route_peak` as `j_rt`.
6. **Memory / Transformers 5.12.x CUDA Safety**:
   - Check for any accidental `[1, H_q, 16384, 16384]` allocation, `NaN` in all-masked softmax rows, `bfloat16`/`float32` dtype mismatches, or `transformers 5.12.x` `Qwen2RotaryEmbedding` / `apply_rotary_pos_emb` / `RMSNorm` API incompatibilities (including `position_ids` shape `[1, T]` and `cos/sin` broadcasting).
   - Verify `metrics.py` handles LongMemEval parenthetical answers (e.g. `'25 minutes and 50 seconds (or 25:50)'`) and R6 4-digit regex cleanly without crashes.
7. **Test Suite Quality (`hegelkv/tests/test_sota_bench.py`)**:
   - Check whether the 7 tests actually verify what they claim (no vacuous assertions).

## Output Format
Produce a concise audit report ending with an exact final line:
- `VERDICT: PASS_P0_ZERO` (if zero P0 bugs exist)
- OR `VERDICT: FAIL_P0_<count>` (listing every P0 with exact `file:line`, failure mechanism, and minimal fix).
