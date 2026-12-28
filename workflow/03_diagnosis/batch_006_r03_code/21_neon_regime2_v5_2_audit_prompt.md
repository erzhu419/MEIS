# Independent Read-Only Tier-L Code & Anti-Cheating Audit — Stage 0A v5.2 (`v5.2_evicted` Path-1 Feasibility Factorial)

Please respond strictly in **English**.

## Scope & Context
You are performing an independent, **read-only** forensic audit of **Stage 0A v5.2** (`git diff 852b7a8..HEAD` on branch `meis-v2-concentric-kv` in `/home/erzhu419/mine_code/MEIS`) **before** we launch the Turn-9 §7.1 authorized 4-GPU 2×2 factorial (`E0..E3` using `C2=remapkv_hybrid` + `C0=attuner_qlora` evicted integrity control; `seed=78`, 4K, 250 steps, `B=4`, `lr=1e-3`, `preserve_weight=0.25`, `eval_pairs=64` balanced dev pairs).

Modified code files (`852b7a8..HEAD`):
- `remapkv/regime2/rope_adapter.py`
- `remapkv/regime2/stage0a_benchmark.py`
- `remapkv/regime2/stage0a_runner.py`
- `remapkv/tests/test_regime2_stage0.py`

## Mandatory Audit Checklist (Inspect Exact Diff & Code Line-by-Line; Do NOT Modify Any Files)

1. **Frozen File Integrity**:
   - Confirm `remapkv/core.py` (`11373479b67647baf5dd66e9df61fb89da8685125703c4def9e31afe3605ae76`), `remapkv/phase2_benchmark.py` (`c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`), archived `remapkv/runs/` JSONs, and frozen MEIS v1 directories are untouched.

2. **All 5 Turn-8/Turn-9 v5.2 Audit Repairs (`P0-A`, `P0-B`, `P1-1..4`)**:
   - **`P0-A`**: Inspect symmetric directive templates (`stage0a_benchmark.py`) across `train`/`dev`/`test` (`approved/rejected`, `selected/declined`; `accepted/excluded`, `confirmed/dismissed`; `adopted/dropped`, `retained/replaced`). Verify ZERO single-world lexical, function-word, punctuation, clause-length, word-count, token-count, or character-count shortcuts remain (all must score exact 50% on aligned 32/64-pair blocks).
   - **`P0-B` & `P1-1`**: Verify `init_span` entity order (`target` vs `unrelated` first) is balanced 50/50, forced opposite-half archive placement is removed, and the combined prior-half heuristic is near chance (`<= 56%`).
   - **`P1-2`**: Verify `mean_state` is computed from 32 predetermined training pairs (`train_32_pairs`) on the final checkpoint using the exact same `directive_kv` mode, completely independent of evaluation examples.
   - **`P1-3` & `P1-4`**: Verify `C0` (`attuner_qlora`) receives trained `evidence_removed_exact`, oracle competence (`copy >= 0.85`, `composition >= 0.60`) is enforced before non-tiny training (using accessible-directive pairs without leaking into evicted training!), `evaluate_evicted_feasibility_gate()` implements Turn-9 §7.2 accurately, and `_verification_error()` fails closed on missing/unverified `request_parity_by_arm`.

3. **Exact Causal `v5.2_evicted` Dual-Prefill Isolation & Anti-Cheating Invariants (Turn-9 §5.2 & §5.3)**:
   - **Branch A (`X_safe`)**: Verify `make_neutral_directive_pair` replaces the exact directive page with equal-width neutral filler, preserves exact RoPE positions without compaction, produces bitwise-identical `prefix_kv` across control and revision worlds, and `excluded_pages=[world.directive_page]` masks `directive_page` BEFORE top-$K$ ranking, routing loss (`training_loss()`), and fine `sparse_attention()`.
   - **Branch B (`X_w^writer`)**: Verify `redact_archive_payloads_for_writer` redacts ALL archive 4-digit codes (zero original target/unrelated codes anywhere in writer prefix!) while preserving exact token lengths and page boundaries, and verify `prefill_evicted_pair()` splices bitwise-identical common-future post-directive hidden states (`h_post_common`) after `directive_page`, discarding writer KV caches immediately after state build.
   - **No Leakage**: Confirm ZERO leakage of `directive_page`, original archive codes, oracle flags, target-page IDs, or question tokens across the boundary in either training or evaluation.
   - **Turn-9 §5.3 Stronger Evidence Tests**: Verify `fixed_state_archive_redacted_exact` and `fresh_payload_rebinding_exact` hold original `M_w` FIXED (never rebuilding `M_w` from the rebound/redacted archive!) and resample ALL archive codes cleanly to fresh disjoint 4-digit codes.
   - **Turn-9 §3 State-Blind Invariants**: Verify `C0`, `zero_state`, and `train_mean_state` MUST yield `0/N` paired accuracy, paired-state swap MUST yield `100%` prediction exchange (`swapped_C == orig_R`, `swapped_R == orig_C`), and `mean_paired_train_loss` records exact paired-batch loss cleanly for the `>= 0.129965` anti-leak check.

4. **Smooth Magnitude-Matched Writer Gate (`writer_gate="smooth"`) & CUDA Graph Stream Isolation (`rope_adapter.py`)**:
   - Verify `alpha_smooth(l) = sigmoid(l - log 5)` matches `alpha_hard(0) = 1/6`, preserves zero-adapter Step-0 equivalence (`0.0` diff), applies identically across BOTH Sherman-Morrison (`_inverse_steps`) and Cholesky/eager paths, masks `~valid` cleanly to `0` (exact no-op on invalid blocks), and isolates `weight_buf` cleanly inside `_capture_inverse_chunk` (updating `weight_buf.copy_(stats_w)` on every replay so gradients and parameter updates are 100% exact across training steps!).
   - **Double-check `Chunk.forward` / `Chunk.backward` in `_capture_inverse_chunk`**: Verify that updating `self.stats.weight` via `optimizer.step()` between training steps ACTUALLY takes effect on the next `Chunk.apply` replay (zero stale cached weight!), and that gradients wrt `(M, G, P, keys, values, logits, stats_weight)` are 100% exact across multiple chunks!

5. **Longitudinal Per-Block Telemetry (`stage0a_runner.py`)**:
   - Verify telemetry snapshots at `{0, 1, 5, 10, 25, 50, 100, steps}` cover `sink`, `init_binding`, `archive`, `directive`, `filler`, `all` (mean pre-gate logit, mean `alpha`, active fraction), `within_pair_delta_M_frob`, `mean_M_frob`, `static_delta_q_norm`, `dynamic_delta_q_norm`, and `writer_grad_norm` / `read_grad_norm`, WITHOUT mutating training RNG, optimizer state, or prefix KV!

## Required Output Format
1. **Verdict for Launching Turn-9 §7.1 2×2 Factorial (`E0..E3` + `C0` evicted control)**: `PASS` or `FAIL` (`P0 = <N>`, `P1 = <M>`, `P2 = <K>`).
2. **Itemized Findings** (file path, line numbers, concrete reproduction/evidence, exact impact, minimal fix).
3. **Checklist Table** covering items 1–5 above.
