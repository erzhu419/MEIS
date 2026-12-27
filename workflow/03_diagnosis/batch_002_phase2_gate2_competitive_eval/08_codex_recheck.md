# Tier-L Batch 002 — **FAIL**

**P0 = 1 · P1 = 1 · Live 4K multi-seed pilot BLOCKED**

The remediation fixes six of the eight findings. Independent adversarial checks exposed two remaining shortcut mechanisms.

## 1. Remaining blockers

### P0-02 — Benchmark shortcuts remain

All four original diagnostic solvers achieve 0% primary paired accuracy. However, a modality-blind solver that selects the **middle matching binding clause** and copies its referenced payload achieves:

| Regime | Length | Paired | Revision |
|---|---:|---:|---:|
| Standard | 4K | 8.69% | 36.82% |
| Contention | 4K | 7.86% | 37.26% |
| Standard | 16K | 8.20% | 37.40% |
| Contention | 16K | 8.15% | 37.65% |

Each cell uses 2,048 pairs from the actual seed-0 validation schedule.

The generator systematically inserts false target assignments around the fork. The existing tests cover first-11 and last-write policies and permit up to 50% primary paired accuracy.

**More seriously**, counting `RULE_OPEN` clauses belonging to the queried rule owner identifies the control versus revision world perfectly. A fully modality-blind solver exploiting this achieved **732/768 (95.31%) paired target accuracy** across the three global-rule stress slices, both lengths and both regimes.

Evidence — [generator lines 226–242](remapkv/phase2_benchmark.py#L226), [lines 285–305](remapkv/phase2_benchmark.py#L285), [shortcut tests](remapkv/tests/test_phase2.py#L74).

### P1-02 — Short learning control admits a perfect shortcut

The saved CUDA results meet every numerical threshold.

| Control | Paired exact accuracy |
|---|---:|
| Oracle copying | 100% |
| A2 | 100% |
| A3 | 100% |
| A4 | 98.44% |
| A7 | 99.22% |

However, I independently achieved **128/128 paired exact accuracy** using only the query alias and final XOR validity to select a fixed record ID, ignoring every earlier binding and destination assignment.

The control demonstrates byte copying and binary routing. It cannot establish binding-dependent learning. I retain this P1 under the requested zero-new-shortcuts standard.

Evidence — [short-control generator](remapkv/phase2_benchmark.py#L495), [training procedure](remapkv/phase2_experiment.py#L580).

## 2. Closure matrix

| Finding | Verdict | Verification |
|---|---|---|
| P0-01 | **PASS** | All six arms, 4K/16K, exact `0.0` address and routing-logit changes |
| P0-02 | **FAIL** | Positional and rule-owner shortcuts |
| P0-03 | **PASS** | Strict historical-only KV exchange, active near-fork controls, distinct asymmetric effects, L2 logging |
| P1-01 | **PASS** | Healthy long-range gradients across all four serial arms |
| P1-02 | **FAIL** | Perfect shortcut in short learning control |
| P1-03 | **PASS** | Explicit prefill boundary retains 128/128 and 512/512 pages across all six arms |
| P1-04 | **PASS** | Paired primary metric, preliminary pilot status, five-seed confirmation safeguards |
| P1-05 | **PASS** | All 15 named slices present, including the full offset/lag grid and object-only diagnostics |

### Independently reproduced gradient norms

| Arm | 4K, lag 1,600 | 16K, lag 4,000 |
|---|---:|---:|
| A2 | 2.846e-4 | 1.319e-4 |
| A3 | 4.989e-5 | 2.196e-5 |
| A4 | 7.249e-5 | 2.203e-5 |
| A7 | 7.991e-6 | 5.296e-6 |

All additional first-training-pair probes across seeds 0–2 and both regimes exceeded `1e-7`.

## 3. Integrity and verification

- **CPU suite:** 156 passed, 2 CUDA-only skipped.
- **Batch 001:** Clean against `25597d1`.
- **Frozen MEIS v1:** 741/741 protected file hashes matched `aeec2c0`.
- **HOLD components:** Zero implemented.
- **CUDA:** Unavailable in this sandbox. Existing CUDA ledgers were inspected. CPU tests used an in-memory workaround for PyTorch's temporary-file initialization.
- **Files modified:** Zero.

## 4. Final disposition

```json
{
  "audit": "Batch_002_Tier_L_Cycle_1_Recheck",
  "baseline_commit": "25597d1",
  "verdict": "FAIL",
  "p0_count": 1,
  "p1_count": 1,
  "open_findings": ["P0-02", "P1-02"],
  "closed_findings": [
    "P0-01", "P0-03", "P1-01",
    "P1-03", "P1-04", "P1-05"
  ],
  "full_suite_passed": 156,
  "full_suite_cuda_skipped": 2,
  "payload_independence": "PASS",
  "frozen_integrity": "PASS",
  "hold_guard": "PASS",
  "gate2_status": "HOLD",
  "authorize_live_multi_seed_pilot": false,
  "authorize_4k": false,
  "authorize_16k": false,
  "authorize_gate3": false,
  "authorize_regime2": false,
  "next_action": "REMEDIATE_SHORTCUTS_AND_REAUDIT",
  "files_modified": 0
}
```

**Do not launch the pilot.** Randomize target-clause placement without predictable false-assignment patterns, balance rule-owner counts across worlds, and randomize short-control alias-to-record mappings before rechecking.