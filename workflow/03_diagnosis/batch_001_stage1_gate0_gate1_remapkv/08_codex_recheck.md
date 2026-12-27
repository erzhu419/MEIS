# Verdict — FAIL

**Block Phase II (Batch 002).** Two findings remain open under their original audit classifications.

**`p0_count = 1` · `p1_count = 1`**

## Verification results

| Finding | Verdict | Evidence |
|---|---|---|
| P0-01 | PASS | Random orthogonal projections, rotated subspaces, separate analytic control. Trainable `gamma` starts at the prescribed neutral `1.0`. |
| P0-02 | **FAIL** | A single surface coordinate perfectly reconstructs primary admission labels. |
| P0-03 | PASS | Mixed-batch signed-zero preservation verified across all three implementations. |
| P1-01 | **FAIL** | Numerical fallback remains insufficient and permits future-token interference. |
| P1-03 | PASS | Distinct probes, within-world elementary-write SVD, correct positive and negative controls. |
| P1-04 | PASS | Consistent projection and separate gradient/state-growth telemetry. |
| P1-05 | PASS | Three-seed initial success and five-seed confirmation correctly separated. |
| P2-02 | PASS | Routing-logit margin implementation and aggregates reconcile. |

## Remaining blockers

### P0-02 — Single-feature admission shortcut

[benchmark.py:39–53,360–377](remapkv/benchmark.py#L39)

The following threshold recovered **every admission label across all 6,144 primary pairs**:

```python
utterance_features[..., 10] > 1.3
```

More decisively, replacing the trained admission MLP with a single-coordinate threshold fitted exclusively on training examples **still passed every implemented Gate 1 criterion across all three seeds**.

The MLP contains no hardcoded label formula, and OOD templates are disjoint. The shortcut is split-specific, but the registered gate demonstrably accepts it. The [existing regression test](remapkv/tests/test_benchmark_phase1.py#L125) misses this case.

### P1-01 — Residual Mode S causality violation

[phase1_experiment.py:209–225](remapkv/phase1_experiment.py#L209)

Using constructed FP32 weights on generated episode 178, I independently reproduced:

| Measurement | Original | Future-token perturbation |
|---|---:|---:|
| Token 1 admission | 0 | 0.003364 |
| Token 14 selected page | 4 | 6 |
| Dense reference selected page | 6 | 6 |

Changing one feature at token 15 triggered whole-stream fallback. The original prediction norm was `2.0248e-6`, just outside the new guard.

This violates Gate 0 future-token invariance. No evidence establishes that the recorded training trajectory encountered this case.

## Independent reproduction

All **70/70 tests passed**. CPU replay reproduced the primary CUDA ledger results on identical held-out episodes.

| Metric | Step 0 | Trained |
|---|---:|---:|
| Target accuracy | 0.8464% | 100% |
| Paired correctness | 0% | 99.9837% |
| Interchange success | 0% | 99.9837% |
| Gate 1 seeds passing | 0/3 | 3/3 |

Both ledgers reconciled without arithmetic mismatches. CUDA was unavailable, and the unused distributed RPC import was disabled in memory for read-only execution. One secondary probe differed during CPU replay.

No HOLD components were found. All 738 frozen v1 files matched `aeec2c0` byte-for-byte. Zero tracked modifications exist outside `remapkv/`. Seventeen pre-existing untracked workflow/review files lack an independently available pre-repair checksum baseline.

```json
{
  "batch": "001",
  "cycle": 1,
  "verdict": "FAIL",
  "p0_count": 1,
  "p1_count": 1,
  "open_findings": ["P0-02", "P1-01"],
  "tests_passed": 70,
  "tests_total": 70,
  "gate0_strict_contract": "FAIL",
  "gate1_numeric_thresholds": "PASS",
  "gate1_untrained_seeds_passing": 0,
  "gate1_trained_seeds_passing": 3,
  "gate1_initial_3seed_passed": true,
  "gate1_confirmed": false,
  "single_feature_shortcut_verified": true,
  "future_token_invariance_violation": true,
  "ledger_internal_mismatches": 0,
  "hold_violations": 0,
  "frozen_v1_files_changed": 0,
  "audit_files_modified": 0,
  "phase_II_authorized": false
}
```

**Disposition:** Require Cycle 2 remediation of the admission shortcut and Mode S causal equivalence before advancing to Batch 002.