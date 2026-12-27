# Tier-L Fast Read-Only Audit — Batch 002B (Turn-3 Parity Fixes, Gate 2 Guards & Modified Path C)

You are an independent **read-only** forensic auditor (`gpt-6.3-astra @ ultra`, fresh session) auditing the diff since commit `8db60d0` (`remapkv/phase2_models.py`, `remapkv/phase2_experiment.py`, `remapkv/tests/test_phase2.py`).

**Language Requirement**: Write your entire report strictly in **English**.
**Sandbox**: `read-only` (do NOT edit any file).

## Required Verification Checks
1. **Diff Scope & Anti-Drift**: Inspect `git diff 8db60d0 --stat` and confirm ONLY `remapkv/phase2_models.py`, `remapkv/phase2_experiment.py`, `remapkv/tests/test_phase2.py`, regenerated 4K smoke JSONs, and `workflow/` files changed (`remapkv/phase2_benchmark.py`, Batch 001, and frozen MEIS v1 untouched).
2. **Architectural Parity (`remapkv/phase2_models.py`)**:
   - Verify full-width `admission` on `A3/A4` (`full_admission=True`) and `read_norm` on `A1/A2/A3/A4/A7` (`use_read_norm=True`), exact byte-identical `A3 == A4` `state_dict` and `resource_profile()`, full-width context trunk charged once in `resource_profile()`, and all 4 serial arms within `±8%` params (`A3/A4` within `+3%` of `A2`).
   - Verify `StandaloneCopyReader` has ZERO recurrent parameters, shares ONLY the exact non-recurrent whitelist (`embedding`, `second_norm`, `reader`, `second_ffn`, `final`, `payload`), applies random query perturbations during training, and preserves exact `0.0` payload-swap routing invariance when loaded into all 6 arms.
3. **Modified Path C Zero-Leakage & Fairness (`remapkv/phase2_experiment.py`)**:
   - Line-by-line verify `lexical_alignment_losses` (`L_QK + L_VA`) NEVER touches `gold_pages`, `gold_payloads`, `event_labels`, or world labels, treats valid and rejected clauses symmetrically, applies equally across serial arms (`A2/A3/A4/A7`), and uses static-shape ops compatible with CUDA Graphs.
   - Verify stratified 3-group event loss `(P, R, B)` handles empty groups safely without NaN.
   - Verify `soft_routing=True` ONLY activates during the training warmup fraction (`step < int(steps * soft_fraction)`) and NEVER during scored evaluation (hard `K=1` raw-token inference always).
4. **Gate 2 Integrity Fixes**:
   - Verify `gate2()` rejects cross-length route switching (4K Quality + 16K Efficiency -> `GATE2_CONFIRMED_STOP`), enforces `residual_contention` `<= 1.0 pp` local-probe non-inferiority across competitors, computes pooled `conditional_copy_given_paired_pages` ($P(Y \mid H)$) cleanly (`None` when `H=0`), and `load_prior()` checks all new protocol fields.
5. **Run `/usr/bin/python3 -m pytest remapkv/tests/ -q`** and report exact pass/fail/skip counts.

## Output Format
Crisp Markdown report with:
- **Verdict**: `PASS` or `FAIL`, `P0 = <N> · P1 = <M>`, `authorize_stages_1_to_4_canary: true | false`.
- Compact evidence table per check with `file:line`. Do NOT invent P2 pedantry as P0/P1 blockers.
