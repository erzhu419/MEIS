# Independent Read-Only Tier-L Forensic Audit — Stage 0A v3 + v4 (`84350cf..52c4ebc`)

Please perform a strict, independent, **read-only** forensic audit of commits `97db086` and `52c4ebc` on branch `meis-v2-concentric-kv` (`git diff 84350cf..52c4ebc`) and respond strictly in **English**.

Do NOT modify any files in the repository.

## Audit Checklist (Verify Directly Against Code & Tests)

1. **P0/P1/P2 Closure from `09_codex_regime2_v2_audit.md`**:
   - Does `_merge_reports()` fail closed on: (a) shards failing `sparse_headroom_ok` / `oracle_competent` (`DIAGNOSTICALLY_INADEQUATE`, never `GO`), (b) empty `verification=[]` (`INVALID`), (c) non-28L / non-production `settings` (`INVALID`), (d) missing shard keys or malformed JSON (`INVALID`, never raw `KeyError` or `ValueError`), and (e) `verified=False`?
   - Does `evaluate_stage0a_gate()` enforce full `trained_eval_prefix_kv_checks` (`8 * eval_pairs` for `remapkv`, `4 * eval_pairs` for competitors), `unrelated_control_exact`/`unrelated_revision_exact`/`unrelated_degradation_pp` exact arithmetic consistency, and Fréchet joint bounds on `control_exact`/`revision_exact`/`both_worlds_exact`?
2. **Benchmark Integrity & Anti-Shortcut Verification (`remapkv/regime2/stage0a_benchmark.py`)**:
   - Inspect word slots (`Alpha/Beta/Gamma/Delta`), 4-digit split-disjoint codes (`0001–9999`), 1,000-line non-numeric prose filler, `:\n` archive delimiter, and assistant `Code: ` prompt anchor.
   - Verify ZERO payload leakage into suffix/question/unrelated_question, ZERO page-0 or local-window record leakage, ZERO cross-split overlap (entities, codes, templates), and ZERO entity collision with slot names.
   - Verify whether ANY simple shortcut (last tag, target-only last tag, first directive tag, optimal 3^3 rejected-tag inversion, paired tag-frequency multiset, or any other hidden textual/length/position cue between `control_doc` and `revision_doc`) can beat the expected chance ceilings across 256 pairs!
3. **Lossless Performance Optimizations (`remapkv/regime2/rope_adapter.py` & `stage0a_runner.py`)**:
   - **Gathered `sparse_attention()`**: Check mathematically for ANY subtle bug — double-counting tokens between sink page 0, selected remote pages / `oracle_pages`, and `local_window`; straddling pages; `prefix_len < page_size`; `top_k == 0`; `top_k > n_remote`; online causal mask; BF16/FP32 numerical parity; and `L_route` gradient flow through `page_scores`.
   - **`prefill_pair()`**: Verify physical KV independence between returned `(control, revision)` prefixes (no shared mutable buffers, no cross-world contamination), exact causal equivalence with independent `prefill()`, and correct `position_ids` handling for shifted-position evaluation.
   - **`fingerprint_prefix_kv()`**: Verify complete all-byte coverage across all layers/heads/tokens/channels (no stride skipping, no unhashed tail bytes, no silent truncation), verify `hash_prefix_kv()` exact SHA-256 is still preserved for `_verify_implementations()` and pair-0 of `_evaluate()`, and verify `_verification()` still catches prefix KV mutation cleanly.
   - **`PrefixWriter` CUDA solver fallback**: Verify `core.cached_solve32` + `core.SolvedSupport` forward/backward correctness and clean fallback on older PyTorch versions (`torch 2.5.1`).
   - **Resource parity & Step-0**: Verify `adapter_resource_profile()` and Step-0 equivalence remain exact and ungamed.
4. **Frozen Asset & Whitelist Integrity**:
   - Verify `sha256sum remapkv/phase2_benchmark.py` == `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`.
   - Verify `git diff --name-only 84350cf..52c4ebc` contains ONLY `remapkv/regime2/{rope_adapter,stage0a_benchmark,stage0a_runner}.py`, `remapkv/tests/test_regime2_stage0.py`, and docs commits cleanly separated (`97db086` and `52c4ebc` touch only the authorized Python files).

## Output Format
Start with a clear **Verdict** (`PASS` or `FAIL`) and exact severity counts (`P0: X · P1: Y · P2: Z`), followed by concise evidence-backed findings with exact file/line references. Keep everything in English.
