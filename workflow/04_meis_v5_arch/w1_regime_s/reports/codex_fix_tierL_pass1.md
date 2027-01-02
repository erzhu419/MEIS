**All seven findings are fixed. Parquet staging is implemented. All 68 tests passed.**

### Repair summary

| Finding | Verified result |
|---|---|
| L1-01 | Both attention stacks isolate structured queries. C4 rejected-payload substitutions produce exactly `0.0` logit difference on generated M6 and partially and fully revoked F3 histories. |
| L1-02 | Physical header projections match **C4 = C2 = direct_ptr = 16** on both F1 layouts. C4 uses 8+8 inspections with differentiable bucket supervision. The isolated ceiling remains `31/256`. |
| L1-03 | Held-out generation uses `202601`. Contrasts report matched per-seed and pooled paired confidence intervals. |
| L1-04 | G2 uses physical chunk offsets across document boundaries. |
| L1-05 | Both end-to-end and retrieval-controlled F2 panels execute and appear in JSON and Markdown. |
| L1-06 | Independent cosine horizon implemented. Step-96 learning rates match exactly for the requested 96-update and 512-update runs. |
| L1-07 | Distinct canary filenames and checkpoints, diagnostic exclusion from graduation gates, and planned-budget G6 forecasting implemented. |
| Parquet | Removed the `datasets` dependency. Added sequential Hub downloads, bounded PyArrow streaming and temporary cache cleanup while preserving tokenizer, manifest, mirror retry and skip-existing behavior. |

### Modified files

**Production — 9 files**

- `meis_v5/arms.py`
- `meis_v5/benchmarks/__init__.py`
- `meis_v5/benchmarks/f1_binding.py`
- `meis_v5/benchmarks/f2_interference.py`
- `meis_v5/data_mix.py`
- `meis_v5/train_regime_s.py`
- `meis_v5/eval_regime_s.py`
- `meis_v5/aggregate_regime_s.py`
- `meis_v5/stage_lm_data.py`

**Tests — 5 files**

- `tests/v5/test_backbone_and_causality.py`
- `tests/v5/test_benchmarks_and_anti_shortcut.py`
- `tests/v5/test_train_eval_smoke.py`
- `tests/v5/test_eval_panels.py` — new
- `tests/v5/test_stage_lm_data.py` — new

**Zero edits outside the whitelist.** `backbone.py`, `config.py`, `contracts.py` and all frozen directories remain unchanged. The pre-existing untracked `workflow/` files were untouched. `git diff --check` passed.

### Verification

Final `scheduleurm` task **`t246263`** completed successfully on `node005`.

```bash
python3 -m pytest -W error -p no:anyio -v tests/v5/
```

```text
============================= 68 passed in 15.92s ==============================
```

Earlier attempts and automatic retries were `t246257`, `t246259`, `t246260`, `t246261`, and `t246262`. They encountered an LWW ordering regression and subsequently a stale remote workspace. Both issues were resolved before the successful run.

<details>
<summary>Exact final pytest output</summary>

```text
============================= test session starts ==============================
platform linux -- Python 3.10.20, pytest-9.2.0, pluggy-1.6.0 -- /home/zhengliang01/scheduleurm_work/conda_envs/freqduet-cpu-py310/bin/python3
rootdir: /home/zhengliang01/scheduleurm_work/MEIS/.meis_v5_wt
collecting ... collected 68 items

tests/v5/test_backbone_and_causality.py::test_backbone_param_count_exact PASSED [  1%]
tests/v5/test_backbone_and_causality.py::test_atms_grounded_closure_and_circular_support PASSED [  2%]
tests/v5/test_backbone_and_causality.py::test_gate_g0_causality_and_doc_reset[full_causal] PASSED [  4%]
tests/v5/test_backbone_and_causality.py::test_gate_g0_causality_and_doc_reset[swa_256] PASSED [  5%]
tests/v5/test_backbone_and_causality.py::test_gate_g0_causality_and_doc_reset[local4_swa12] PASSED [  7%]
tests/v5/test_backbone_and_causality.py::test_gate_g0_causality_and_doc_reset[c3_loglinear] PASSED [  8%]
tests/v5/test_backbone_and_causality.py::test_tiled_attention_bounds PASSED [ 10%]
tests/v5/test_backbone_and_causality.py::test_gate_g0_c4_counterfactual_invariance PASSED [ 11%]
tests/v5/test_backbone_and_causality.py::test_generated_query_reset_by_arm[full_causal] PASSED [ 13%]
tests/v5/test_backbone_and_causality.py::test_generated_query_reset_by_arm[swa_256] PASSED [ 14%]
tests/v5/test_backbone_and_causality.py::test_generated_query_reset_by_arm[local4_swa12] PASSED [ 16%]
tests/v5/test_backbone_and_causality.py::test_generated_query_reset_by_arm[c3_loglinear] PASSED [ 17%]
tests/v5/test_backbone_and_causality.py::test_generated_query_reset_by_arm[c1_sparse] PASSED [ 19%]
tests/v5/test_backbone_and_causality.py::test_generated_query_reset_by_arm[c1_diff] PASSED [ 20%]
tests/v5/test_backbone_and_causality.py::test_generated_query_reset_by_arm[c2_fixed] PASSED [ 22%]
tests/v5/test_backbone_and_causality.py::test_generated_query_reset_by_arm[direct_ptr] PASSED [ 23%]
tests/v5/test_backbone_and_causality.py::test_generated_query_reset_by_arm[c4_rtr] PASSED [ 25%]
tests/v5/test_backbone_and_causality.py::test_c4_generated_m6_competitor_substitution PASSED [ 26%]
tests/v5/test_backbone_and_causality.py::test_c4_generated_f3_revoked_substitution[version_replacement-False] PASSED [ 27%]
tests/v5/test_backbone_and_causality.py::test_c4_generated_f3_revoked_substitution[chain-True] PASSED [ 29%]
tests/v5/test_backbone_and_causality.py::test_f2_competition_and_hard_scope[c1_sparse] PASSED [ 30%]
tests/v5/test_backbone_and_causality.py::test_f2_competition_and_hard_scope[c1_diff] PASSED [ 32%]
tests/v5/test_backbone_and_causality.py::test_f2_competition_and_hard_scope[direct_ptr] PASSED [ 33%]
tests/v5/test_backbone_and_causality.py::test_f2_competition_and_hard_scope[c2_fixed] PASSED [ 35%]
tests/v5/test_backbone_and_causality.py::test_f2_competition_and_hard_scope[c4_rtr] PASSED [ 36%]
tests/v5/test_backbone_and_causality.py::test_generated_f1_physical_header_inspections[make_f1_sample] PASSED [ 38%]
tests/v5/test_backbone_and_causality.py::test_generated_f1_physical_header_inspections[make_f1_isolated_access_sample] PASSED [ 39%]
tests/v5/test_backbone_and_causality.py::test_c4_bucket_miss_has_dense_supervision_without_label_peeking PASSED [ 41%]
tests/v5/test_backbone_and_causality.py::test_f1_continuation_links_reach_the_conditional_address PASSED [ 42%]
tests/v5/test_backbone_and_causality.py::test_gate_g0_c1_diff_quarantine_zero_grad PASSED [ 44%]
tests/v5/test_backbone_and_causality.py::test_gate_g1_physical_replay_equivalence[local4_swa12] PASSED [ 45%]
tests/v5/test_backbone_and_causality.py::test_gate_g1_physical_replay_equivalence[c4_rtr] PASSED [ 47%]
tests/v5/test_backbone_and_causality.py::test_text_reader_replay_with_partial_tail[None-c4_rtr] PASSED [ 48%]
tests/v5/test_backbone_and_causality.py::test_text_reader_replay_with_partial_tail[None-c1_diff] PASSED [ 50%]
tests/v5/test_backbone_and_causality.py::test_text_reader_replay_with_partial_tail[None-c2_fixed] PASSED [ 51%]
tests/v5/test_backbone_and_causality.py::test_text_reader_replay_with_partial_tail[21-c4_rtr] PASSED [ 52%]
tests/v5/test_backbone_and_causality.py::test_text_reader_replay_with_partial_tail[21-c1_diff] PASSED [ 54%]
tests/v5/test_backbone_and_causality.py::test_text_reader_replay_with_partial_tail[21-c2_fixed] PASSED [ 55%]
tests/v5/test_backbone_and_causality.py::test_checkpoint_upper_backward_matches_eager PASSED [ 57%]
tests/v5/test_backbone_and_causality.py::test_c3_loglinear_scan_vs_sequential_parity PASSED [ 58%]
tests/v5/test_backbone_and_causality.py::test_c4_exact_path_marginal_and_gradients PASSED [ 60%]
tests/v5/test_backbone_and_causality.py::test_c2_reranking_stays_inside_the_fixed_shortlist PASSED [ 61%]
tests/v5/test_backbone_and_causality.py::test_c4_fresh_address_and_no_binding_control PASSED [ 63%]
tests/v5/test_backbone_and_causality.py::test_hard_header_budgets_and_label_blind_selection PASSED [ 64%]
tests/v5/test_backbone_and_causality.py::test_all_9_arms_forward_backward_tiny[full_causal] PASSED [ 66%]
tests/v5/test_backbone_and_causality.py::test_all_9_arms_forward_backward_tiny[swa_256] PASSED [ 67%]
tests/v5/test_backbone_and_causality.py::test_all_9_arms_forward_backward_tiny[local4_swa12] PASSED [ 69%]
tests/v5/test_backbone_and_causality.py::test_all_9_arms_forward_backward_tiny[c3_loglinear] PASSED [ 70%]
tests/v5/test_backbone_and_causality.py::test_all_9_arms_forward_backward_tiny[c1_sparse] PASSED [ 72%]
tests/v5/test_backbone_and_causality.py::test_all_9_arms_forward_backward_tiny[c1_diff] PASSED [ 73%]
tests/v5/test_backbone_and_causality.py::test_all_9_arms_forward_backward_tiny[c2_fixed] PASSED [ 75%]
tests/v5/test_backbone_and_causality.py::test_all_9_arms_forward_backward_tiny[direct_ptr] PASSED [ 76%]
tests/v5/test_backbone_and_causality.py::test_all_9_arms_forward_backward_tiny[c4_rtr] PASSED [ 77%]
tests/v5/test_backbone_and_causality.py::test_all_c4_ablations_and_all_quarantined_safe PASSED [ 79%]
tests/v5/test_benchmarks_and_anti_shortcut.py::test_f1_counterbalance_and_no_dag_shortcut PASSED [ 80%]
tests/v5/test_benchmarks_and_anti_shortcut.py::test_f1_isolated_access_ceiling PASSED [ 82%]
tests/v5/test_benchmarks_and_anti_shortcut.py::test_f2_m1_to_m7_invariants PASSED [ 83%]
tests/v5/test_benchmarks_and_anti_shortcut.py::test_f3_atms_7step_circular_and_tiers PASSED [ 85%]
tests/v5/test_benchmarks_and_anti_shortcut.py::test_data_mix_proportions_and_boundary_pos PASSED [ 86%]
tests/v5/test_benchmarks_and_anti_shortcut.py::test_stage_lm_data_manifest_helper PASSED [ 88%]
tests/v5/test_eval_panels.py::test_fixed_worlds_and_controlled_f2_twins PASSED [ 89%]
tests/v5/test_eval_panels.py::test_contrasts_match_training_seed_and_world_before_pooling PASSED [ 91%]
tests/v5/test_eval_panels.py::test_scoreboard_forecasts_planned_budget_and_excludes_canaries PASSED [ 92%]
tests/v5/test_stage_lm_data.py::test_parquet_streams_and_early_cleanup PASSED [ 94%]
tests/v5/test_train_eval_smoke.py::test_train_resume_and_opt_cleanup PASSED [ 95%]
tests/v5/test_train_eval_smoke.py::test_cosine_horizon_and_canary_budget PASSED [ 97%]
tests/v5/test_train_eval_smoke.py::test_eval_schema_and_oom_safety PASSED [ 98%]
tests/v5/test_train_eval_smoke.py::test_aggregate_paired_bootstrap_holm_and_gates PASSED [100%]

============================= 68 passed in 15.92s ==============================
```

</details>

### Limitations

The M6 test checks all 15 competitors under controlled retrieval and every rejected record under learned retrieval. Learned retrieval can still select an incorrect record.

Parquet verification used real multi-row-group files with stubbed Hub access. Live corpus downloads, mirror failover and GPU training remain untested.