# Tier-L Pass-2 (DIFF-ONLY) Verification — MEIS v4 Wave 2 Cycle-1 Fixes

Respond strictly in **English**.

## Scope & Hard Rule (Pass 2 = DIFF-ONLY)
This is **Pass 2 (DIFF-ONLY)** verifying the Cycle-1 fixes landed since Pass 1 (`2a809ba` -> current `HEAD`) against `workflow/03_meis_v4/reports/02_tierL_wave2_audit.md`.
- **Do NOT launch a fresh greenfield red-team hunt.** Verify ONLY the Pass-1 P0/P1/P2 items and directly modified diffs in:
  - Track 4: `hegelkv/v4/track4_quotient_fiber.py`, `hegelkv/v4/run_track4.py`, `hegelkv/tests/test_v4_track4.py`, `workflow/03_meis_v4/reports/fix_t4_cycle1_report.md`
  - Track 5: `hegelkv/v4/track5_multihead_metric.py`, `hegelkv/v4/run_track5.py`, `hegelkv/tests/test_v4_track5.py`, `workflow/03_meis_v4/reports/fix_t5_cycle1_report.md`
  - Track 6: `hegelkv/v4/track6_m3_revival.py`, `hegelkv/v4/run_track6.py`, `hegelkv/tests/test_v4_track6.py`, `workflow/03_meis_v4/reports/fix_t6_cycle1_report.md`
  - Track 2A (Cell C): `hegelkv/v4/track2_recompress.py`, `hegelkv/v4/run_track2.py`, `hegelkv/tests/test_v4_track2.py`, `workflow/03_meis_v4/reports/upgrade_t2a_fourcell_report.md`

## Checklist
1. Confirm `git diff --name-only 744ff24 -- remapkv paper* phase* hegelkv/interface.py hegelkv/__init__.py hegelkv/modules hegelkv/quotient hegelkv/sota_bench hegelkv/executor.py hegelkv/train_eval.py hegelkv/r6_qwen_adapter.py` is empty.
2. **Track 4 P0**: Confirm `argmax_switch_rate` and class contraction deduplicate best feasible non-STOP score per `(request, physical target)` first, and `t4_contract_off_matched` exists cleanly.
3. **Track 4 P1**: Confirm sham permutation permutes edge weights with weighted reciprocity (`weight[u->v] == weight[v->u]`).
4. **Track 5 P1**: Confirm `t5_causal_reflector` (zero gold access), `t5_metric_tensor_h1` (bilinear H=1), and `multi_transposition_2rule` (4-probe orthogonal swap, randomized `probe_mix`) are implemented cleanly with no label leakage.
5. **Track 6 P0**: Confirm native R2 persistence activates on `BBB`, rejects `BAB`, separates candidate eligibility from commit supervision in training, and produces nonzero `native_persistence_ablation_logit_diff`.
6. **Track 6 P1**: Confirm rotated surface cues, `abs_coord_baseline_acc`, and `episode_false_commit_rate` are implemented cleanly.
7. **Track 2A Cell C**: Confirm `recomp_reprefill_physical_pos` uses identical compact token IDs as Cell D, passes original physical `position_ids`, continues decode from `state.next_position`, and leaves caller `PrefixState` unmutated.
8. **P2**: Confirm `test_protected_paths*` guards pass cleanly (skip when `.git` absent).

## Output
Write your concise structured verdict (`VERDICT: PASS_P0_ZERO` or `VERDICT: FAIL_P0_OPEN`) directly to `workflow/03_meis_v4/reports/02_tierL_wave2_reverify.md`? NO — you are read-only! Return the full structured markdown report in your final message (it will be saved cleanly to `workflow/03_meis_v4/reports/02_tierL_wave2_reverify.md` via `-o`).
