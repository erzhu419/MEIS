Implemented the Week-1b three-arm repair pilot on `meis-v5-hegel-attention`.

### Changes

| Whitelisted file | Insertions | Deletions |
|---|---:|---:|
| `meis_v5/contracts.py` | 3 | 0 |
| `meis_v5/benchmarks/f3_atms_revision.py` | 4 | 1 |
| `meis_v5/arms.py` | 470 | 481 |
| `meis_v5/eval_regime_s.py` | 32 | 7 |
| `meis_v5/train_week1b.py` | 299 | 0 |
| `tests/v5/test_week1b_pilot.py` | 274 | 0 |
| **Total** | **1,082** | **489** |

### Key design decisions

- **P0-1** — Independent route-stage losses with training-only gold-bucket auxiliary CE.
- **P0-2** — Separate validity labels and eligibility policy, sequence-aware header encoding, and two relational attention rounds restricted to inspected headers.
- **P0-3** — Explicit NULL selection and learned NO_SUPPORT value, with an initial bias favoring eligible records.
- Shared differentiable training and evaluation batching, with teacher routing confined to copy supervision.
- Exact 73-world, 216-answer-label update composition, resumable checkpoints, event-level F3 metrics, and P1–P7 summaries.
- Preserved Week-1a single-sample path and unlabeled graph diagnostics. Development evaluation uses the existing `dev` split.

### Mandatory CPU checks added

1. `test_batched_vs_independent_logits_and_grads`
2. `test_exact_216_answer_labels_per_update`
3. `test_zero_cross_row_payload_leakage_in_train_batch`
4. `test_gold_bucket_auxiliary_ce_nonzero_grad_on_miss`
5. `test_learned_f3_decoupled_validity_targets`
6. `test_f3_aliasing_pair_null_distinct_reader_input`
7. `test_oracle_metadata_isolation_at_inference`
8. `test_copy_alignment_g0_g1_and_week1b_tiny_resume`

### Verification

- **PASS** — Local `python3 -m py_compile` on all six files.
- **PASS** — `git diff --check`.
- **PASS** — Zero tracked diff on frozen paths, protected Week-1a files, and existing tests.
- Only the six whitelisted files were changed by this implementation. Pre-existing workflow files and a script permission change remain untouched.

**Pending Neon verification:** All 72 existing tests and 15 new parametrized cases require the scheduled pytest run. No GPU training or pytest execution was launched. The budget forecast uses measured per-job spending and projected remaining three-arm compute. Actual combined GPU expenditure remains to be measured.