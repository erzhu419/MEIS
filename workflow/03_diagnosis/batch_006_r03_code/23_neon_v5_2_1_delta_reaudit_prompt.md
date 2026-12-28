# Fast Delta Read-Only Re-Audit — Stage 0A v5.2.1 (`a133c4e..HEAD`)

Please respond strictly in **English**. Do NOT modify any files.

This is a focused **delta re-audit** of our v5.2.1 patch (`git diff a133c4e..HEAD`, touching ONLY `stage0a_benchmark.py`, `stage0a_runner.py`, and `test_regime2_stage0.py`; `rope_adapter.py`, `core.py`, and `phase2_benchmark.py` remain byte-identical).

Verify ONLY the closure of your `21_codex_regime2_v5_2_audit.md` findings:
1. **`P0-1` (Lexical / Tokenizer Shortcuts)**: Verify `S12_update_and` (`Update: Project {name} now {pos} {container} {off} and {neg} {container} {rej}.\n`) + 6 split-disjoint verb pairs (`keeps/drops`, `adopts/avoids`; `selects/rejects`, `approves/declines`; `chooses/ignores`, `trusts/blocks`) achieve exact `13` Qwen2.5 tokens across all splits/orders, exact equal verb character lengths, **exact 50/50 Qwen token-ID ordering (`id(pos) < id(neg)`)**, **exact 50/50 alphabetical ordering**, and exact 50/50 structural/punctuation/`and`/`now`/clause-length symmetry. *(Do NOT invent post-hoc arbitrary letter-subset rules like `[aot]` over 6 fixed English word pairs — verify genuine structural, length, alphabetical, and tokenizer-ID balance!)*
2. **`P1-2` (Factorial Request Certification)**: Verify `_screen_gate()`, `evaluate_stage0a_screen_gate()`, and `evaluate_evicted_feasibility_gate()` fail closed when `request_parity_by_arm` is missing, `False`, or non-boolean in either recurrent reports or matching verification records.
3. **`P1-3` (Contradictory Merged Evicted Evidence)**: Verify integer outcome counts, even flip counts under 100% swap exchange, exact `lost == full` & `gained == shuffled` identities, and state-blind `C0` `fresh_payload_rebinding_exact == 0.0` + `fixed_state_archive_redacted_exact` evaluation & enforcement.
4. **`P2-1` (Strict C0 Loss Floor)**: Verify `0.129900` is rejected and `0.129965` is accepted (`1e-6` FP32 tolerance).
5. **No Regressions**: Verify `core.py`, `phase2_benchmark.py`, and `rope_adapter.py` are byte-identical to `a133c4e` and that no new `P0` bug was introduced. *(Note: `P0-2` live pretrained 64-pair `seed 78` `dev` and `test` verification is running in parallel on `jtl110gpu` right now — our pre-patch live probe of exact `S12_update_and` already measured `dev = 63/64 copy, 39/64 comp` and `test = 63/64 copy, 41/64 comp`.)*

Output a concise `PASS` / `FAIL` (`P0 = <N>`, `P1 = <M>`, `P2 = <K>`) verdict for launching the Turn-9 §7.1 2×2 factorial (`E0..E3` + `C0` evicted control) once the parallel official `seed 78` `dev` verification confirms `copy >= 55/64` and `comp >= 39/64`.
