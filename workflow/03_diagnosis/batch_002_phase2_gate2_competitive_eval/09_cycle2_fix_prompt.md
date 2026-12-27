# Neon Surgical Harness Prompt — Batch 002 Cycle-2 Final Cleanup (`P0-02` & `P1-02`)

Please respond entirely in **English**.

## Mission
Close the **ONLY two remaining findings** from `workflow/03_diagnosis/batch_002_phase2_gate2_competitive_eval/08_codex_recheck.md` (`P0-02` and `P1-02`; all 6 other findings `P0-01`, `P0-03`, `P1-01`, `P1-03`, `P1-04`, `P1-05` ALREADY PASSED!). Do NOT regress any passing invariant or gradient-parity check!

### Strict File Whitelist
- Allowed edits: ONLY `remapkv/phase2_benchmark.py`, `remapkv/phase2_experiment.py`, `remapkv/tests/test_phase2.py`, and updated smoke/short-control JSONs in `remapkv/runs/phase2_gate2/`.
- Do NOT touch `remapkv/phase2_models.py` (unless strictly needed — it already passed `P0-01`, `P0-03`, `P1-01`, `P1-03`!), Batch 001 files (`25597d1`), frozen MEIS v1 files, `md/`, `reviews/`, or `workflow/`.

---

## Exact Surgical Fixes

### 1. Close `P0-02` Permanently (Eliminate Rule-Owner Count & Middle-Clause Placement Shortcuts)
1. **Balance `RULE_OPEN` counts across Control & Revision worlds (`phase2_benchmark.py:285–305`)**:
   - On ALL global-rule slices (`global_rule_compatible`, `global_rule_incompatible_perm`, `global_rule_plus_local_churn`), ensure the **exact count and token-template distribution of `RULE_OPEN` clauses owned by the queried rule owner is IDENTICAL across Control and Revision worlds**!
   - Specifically: whenever Revision emits a valid `RULE_OPEN` fork clause for the queried rule owner, Control emits a **matched non-binding (invalid XOR modality) `RULE_OPEN` clause for the SAME queried rule owner at the SAME fork position** (or swaps which world has the valid XOR modality on the same rule owner!), while both worlds also include random balanced invalid `RULE_OPEN` distractors.
   - Verify in `test_phase2.py` that the auditor's **rule-owner count modality-blind solver** achieves **near-chance (`<= 10%` paired accuracy, down from `95.31%`!)** across all three global-rule slices at both 4K and 16K!
2. **Eliminate Predictable Middle-Clause Placement Around the Fork (`phase2_benchmark.py:226–242`)**:
   - Instead of systematically placing a fixed symmetric pattern of false target assignments around the fork (which let a middle-matching-clause solver reach `37%` revision / `8.7%` paired), sample the counts of invalid (XOR-negated) matching-subject clauses **independently and randomly before AND after the fork** (e.g., `n_before ~ Uniform{0, 1, 2, 3}`, `n_after ~ Uniform{0, 1, 2, 3}`, keeping destination mention frequencies balanced across `old`, `new`, and distractor record IDs!).
   - Add the **middle-matching-clause modality-blind solver** AND **any-order-statistic (`first`, `middle`, `second-to-last`, `last`) modality-blind solvers** into `test_phase2.py`, asserting that across primary AND `modality_only_counterfactual` pairs, NO modality-blind order-statistic solver achieves `> 15%` revision or `> 5%` paired accuracy on `modality_only_counterfactual`, and primary paired accuracy stays strictly low (and far below Gate 2)!

### 2. Close `P1-02` Permanently (Randomize Short-Control Alias-to-Record Bindings Per Episode)
- Root cause found by auditor (`phase2_benchmark.py:495`, `phase2_experiment.py:580`): the short learning control used fixed initial record IDs per alias, allowing a shortcut using ONLY `(query_alias, final_XOR_validity)` to achieve `128/128` without reading bindings!
- **Required Fix**:
  1. In the short learning control generator (`phase2_benchmark.py`), sample **completely fresh random record IDs and fresh random alias-to-record-ID bindings AND destinations independently on EVERY episode** (exactly like the full primary generator, just at `seq_len = 512`, `num_pages = 16`, `num_aliases = 4` so fast convergence checks run in `< 30–60s` on RTX 4060!).
  2. Add an anti-shortcut unit test in `test_phase2.py` running the auditor's `(query_alias, final_XOR_validity)` table lookup on the randomized short control and asserting exact accuracy **`<= 15%` (chance `1/16 = 6.25%`)**!
  3. Re-run the CUDA short positive-control learning check (`--short-learning-check`) across `A2`, `A3`, `A4`, `A7` on the **fully randomized** short control (adjusting steps cleanly if needed, e.g., 400–800 short steps takes `< 60s` on RTX 4060!) and verify all 4 arms genuinely learn randomized binding-dependent routing + exact 32-bit copying (`>= 70%` paired exact 32-bit accuracy on 128 independent validation pairs!).

---

## Mandatory Verification Before Returning
1. Run FULL pytest suite: `/usr/bin/python3 -m pytest remapkv/tests/ -v` (100% pass, including new rule-owner-count, middle-clause, and randomized short-control anti-shortcut tests!).
2. Run CUDA `--short-learning-check` across `A2, A3, A4, A7` on the newly randomized short control + CUDA `--smoke` on both regimes (`standard_revision`, `residual_contention`).
3. Confirm zero edits to `phase2_models.py` (or if untouched, verify clean), Batch 001 (`25597d1`), and frozen MEIS v1 (`aeec2c0`).
4. Report exact pytest count, modality-blind order-statistic & rule-owner solver accuracies, randomized short-control lookup shortcut accuracy vs. learned `A2/A3/A4/A7` accuracies, and smoke timing.
