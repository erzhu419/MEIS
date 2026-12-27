# Final Independent Read-Only Confirmation Audit — Stage 0A v4.1 (`52c4ebc..8c433e1`)

Please perform a focused, independent, **read-only** confirmation audit of commit `8c433e1` (`git diff 52c4ebc..8c433e1`) on branch `meis-v2-concentric-kv` against every finding in `workflow/03_diagnosis/batch_006_r03_code/12_codex_regime2_v4_audit.md`, and respond strictly in **English**.

Do NOT modify any files in the repository.

## Verification Checklist
1. **P0 Closure (Direct-pilot frozen-arm immutability bypass)**:
   - Confirm `evaluate_stage0a_gate()` validates `prefix_kv_immutable`, `trained_eval_prefix_kv_immutable`, `trained_eval_prefix_kv_checks`, and duplicate keys on ALL arms (including `dense_frozen`, `sparse_frozen`), and `_run()` mirrors `_merge_reports()`'s fail-closed `not verified -> INVALID` guard.
2. **P1 #1 + P2 #1 Closure (Contradictory verification evidence & duplicate JSON keys)**:
   - Confirm `_verification_error()` rejects mismatched `prefix_kv_sha256_before/after`, `stripped_exact > removal_limit`, and `zero_adapter_max_abs_diff > tolerance` even when boolean flags are `True`.
   - Confirm `_merge_reports()` rejects duplicate JSON keys (`"verified": false, "verified": true`) as structured `INVALID`.
3. **P1 #2 Closure (BF16 gathered `sparse_attention()` parity)**:
   - Confirm FP32 QK scoring (`grouped.float() @ prefix_k.float().mT`) and FP32 compact AV accumulation match the original `84350cf` full-matrix FP32-QK reference with `0/64` changed top-4 page selections and context error `<= 1e-2` in BF16 (`<= 1e-5` in FP32).
4. **P1 #3 Closure (9-shortcut benchmark defense)**:
   - Confirm all 9 heuristics (first/last/target-last, colon offset, shorter/longer by chars/words/Qwen tokens, single-world frequency, paired frequency with first-tag fallback, archive position, optimal 27-mapping rejected-tag inversion) are neutralized (`<= 55%` / `<= 30%`) across 256 pairs on `train`, `dev`, `test`, with zero cross-split overlap and zero leakage.
5. **FP64 Sherman-Morrison `PrefixWriter` + CUDA Graph Replay**:
   - Confirm exact algebraic identity $P_{t+1} = P_t - \frac{\alpha_t (P_t k_t)(P_t k_t)^\top}{1 + \alpha_t k_t^\top P_t k_t}$, zero cross-call CUDA graph aliasing/mutation bugs, valid autograd backward through checkpointed graph replay, and clean fallback behavior.
6. **Frozen Asset & Whitelist**:
   - Confirm `remapkv/phase2_benchmark.py` SHA-256 == `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`, `remapkv/core.py` unchanged, and `8c433e1` touches ONLY the 4 authorized Python files (`remapkv/regime2/{rope_adapter,stage0a_benchmark,stage0a_runner}.py`, `remapkv/tests/test_regime2_stage0.py`).

## Output Format
Start with **Verdict** (`PASS` or `FAIL`) and exact counts (`P0: X · P1: Y · P2: Z`), followed by a concise verification table in English.
