# Surgical Patch v5.2.1 — `S12_update_and` Zero-Shortcut Templates (Restoring 60.9% Dev / 64.1% Test Composition Oracle) + Audit `P1-2`/`P1-3`/`P2-1` Gate Hardening

Please respond strictly in **English**. Modify ONLY `remapkv/regime2/stage0a_benchmark.py`, `remapkv/regime2/stage0a_runner.py`, and `remapkv/tests/test_regime2_stage0.py`. Do NOT modify `remapkv/regime2/rope_adapter.py`, `remapkv/core.py`, or `remapkv/phase2_benchmark.py`.

## Fix 1 — `S12_update_and` Active Single-Subject Templates (`stage0a_benchmark.py` — Closes Audit `P0-2` & `P0-1`)
Live 64-pair `Qwen2.5-1.5B-Instruct` (`seed 78`, 4K) verification proved the passive v5.2 template collapsed `composition_oracle` to 14.1%/21.9%, whereas **`S12_update_and`** passed ALL Turn-9 §7.2 oracle prerequisites cleanly on BOTH splits:
- **`dev` (`seed 78`, 64 pairs)**: `copy_oracle = 63/64 (98.4%)`, `composition_oracle = 39/64 (60.9%)` (**PASS >= 39/64**)
- **`test` (`seed 78`, 64 pairs)**: `copy_oracle = 63/64 (98.4%)`, `composition_oracle = 41/64 (64.1%)` (**PASS >= 39/64**)

Apply these exact changes in `remapkv/regime2/stage0a_benchmark.py`:
1. `_HEADER`:
   ```python
   _HEADER = (
       "Follow ONLY the latest update for each project to find its active {container}, "
       "then output that {container}'s 4-digit code.\n"
   )
   ```
2. `_VERBS` (live-verified on official `Qwen2.5-1.5B-Instruct`: 100% split-disjoint, equal char lengths, 1 Qwen token each, **exact 50/50 Qwen token-ID ordering `id(pos) < id(neg)` per split**, AND **exact 50/50 alphabetical ordering `pos < neg` per split**):
   ```python
   _VERBS = {
       "train": (("keeps", "drops"), ("adopts", "avoids")),       # 5/5 (id_lt=1, alpha_lt=0) + 6/6 (id_lt=0, alpha_lt=1)
       "dev": (("selects", "rejects"), ("approves", "declines")), # 7/7 (id_lt=1, alpha_lt=0) + 8/8 (id_lt=0, alpha_lt=1)
       "test": (("chooses", "ignores"), ("trusts", "blocks")),    # 7/7 (id_lt=1, alpha_lt=1) + 6/6 (id_lt=0, alpha_lt=0)
   }
   ```
3. `_LEAD` & `_templates()`:
   ```python
   _LEAD = "Update: Project {name} now"

   def _templates(container, pos, neg):
       approved = f"{pos} {container} {{off}}"
       rejected = f"{neg} {container} {{rej}}"
       return (f"{_LEAD} {approved} and {rejected}.\n", f"{_LEAD} {rejected} and {approved}.\n")
   ```
4. Update `confirmed_span` and `rejected_span` calculation to match the exact half-open token spans of `f"{pos} {container} {off}"` and `f"{neg} {container} {rej}"` inside the rendered directive!
5. Ensure `TinyTokenizer` vocabulary still covers all words in `_HEADER`, `_VERBS`, `_NOTICES` cleanly, and verify exact uniform Qwen token length `13` across all splits/variants/orders.

## Fix 2 — Audit `P1-2`, `P1-3`, `P2-1` Gate Hardening (`stage0a_runner.py`)
1. **`P1-2` (Fail-Closed Request Certification in Screen/Factorial Merge)**:
   - In `_screen_gate()`, `evaluate_stage0a_screen_gate()`, and `evaluate_evicted_feasibility_gate()`, explicitly require `_request_certified(row["arm"], row.get("request_parity_by_arm"))` on every recurrent row AND require matching positive `request_parity_by_arm` certification in its corresponding `verification` record. Reject missing, `False`, or non-boolean certifications.
2. **`P1-3` (Contradictory Merged Evicted Intervention Validation)**:
   - Under `directive_kv == "evicted"`, also evaluate `fixed_state_archive_redacted_exact` and `fresh_payload_rebinding_exact` on `C0` (`attuner_qlora`) (so `C0` records exact `0.0` fresh rebinding and `<= 1/128` redaction!).
   - In `evaluate_evicted_feasibility_gate()`, enforce:
     - exact integer counts (`abs(rate * 64 - round(rate * 64)) <= 1e-9` for 64-pair accuracies and `abs(rate * 128 - round(rate * 128)) <= 1e-9` for 128-world rates),
     - even `paired_swap_pred_flips` whenever `paired_swap_pred_exchange_rate == 1.0`,
     - exact evicted pair-flip identities: `paired_swap_pairs_lost == round(both_worlds_exact * 64)` and `paired_swap_pairs_gained == round(shuffled_both_worlds_exact * 64)`,
     - state-blind `C0` (`attuner_qlora`) must record `fresh_payload_rebinding_exact == 0.0` (reject missing or nonzero!).
3. **`P2-1` (Strict C0 Loss Floor)**:
   - Tighten the `C0` evicted paired loss floor check from `0.75 * math.log(2) / 4 - 1e-4` to `0.75 * math.log(2) / 4 - 1e-6` (so `0.129900` is rejected while legitimate FP32 rounding at `0.129965` passes).

## Fix 3 — Regression Tests (`test_regime2_stage0.py`)
1. Update existing template/shortcut tests for `S12_update_and` and the 6 new verb pairs (explicitly testing exact 50/50 alphabetical ordering, exact equal verb char length, exact structural/punctuation/function-word/`and`/`now` symmetry = 50%, and Qwen token-ID 50/50 balance).
2. Add targeted unit tests for `P1-2` (missing/`False` `request_parity_by_arm` rejected by `screen_gate`), `P1-3` (odd flips, inconsistent `lost`/`gained`, non-integer accuracy, nonzero `C0` fresh rebinding all rejected), and `P2-1` (`0.129900` rejected by `C0` loss floor).
3. Run `pytest -q remapkv/tests/test_regime2_stage0.py`, `git diff --check`, and verify `remapkv/core.py`, `remapkv/phase2_benchmark.py`, and `remapkv/regime2/rope_adapter.py` are unchanged.
