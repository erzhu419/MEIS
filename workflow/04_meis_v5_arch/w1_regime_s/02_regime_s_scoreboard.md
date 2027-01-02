# MEIS v5 · Regime S Week 1

**12/12 slots · Regime M on hold**

Training 7.059 + overhead 4.000 = **11.059 GPU-h** for available slots.

| Slot | Arm | Seed | FineWeb PPL | F1 std | Reordered | Isolated | F3 learned |
|---|---|---:|---:|---:|---:|---:|---:|
| slot_01 | full_causal | 501 | 570.11 | 0.00% | 0.00% | 0.00% | 0.00% |
| slot_02 | swa_256 | 501 | 534.43 | 0.00% | 0.00% | 0.00% | 0.00% |
| slot_03 | local4_swa12 | 501 | 508.94 | 0.00% | 0.00% | 0.00% | 0.00% |
| slot_04 | c3_loglinear | 501 | 487.49 | 0.00% | 0.00% | 0.00% | 0.00% |
| slot_05 | c1_sparse | 501 | 529.67 | 0.00% | 0.00% | 0.00% | 0.00% |
| slot_06 | c1_diff | 501 | 534.59 | 0.00% | 0.00% | 0.00% | 0.00% |
| slot_07 | c2_fixed | 501 | 530.33 | 0.00% | 0.00% | 0.00% | 0.00% |
| slot_08 | c4_rtr | 501 | 503.34 | 0.00% | 0.00% | 0.00% | 0.00% |
| slot_09 | direct_ptr | 501 | 519.53 | 0.00% | 0.00% | 0.00% | 0.00% |
| slot_10 | direct_ptr | 502 | 507.78 | 0.00% | 0.00% | 0.00% | 0.00% |
| slot_11 | c2_fixed | 502 | 546.60 | 0.00% | 0.00% | 0.00% | 0.00% |
| slot_12 | c4_rtr | 502 | 533.63 | 0.00% | 0.00% | 0.00% | 0.00% |

## F2 interference

M6 measures invariance and M7 requires joint correctness after the authority swap. G4 uses the end-to-end panel.

| Slot | Panel | M1 | M2 | M3 | M4 | M5 | M6 | M7 | M5 − M4 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| slot_01 | End-to-end | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 99.80% | 0.00% | 0.00% |
| slot_01 | Retrieval-controlled | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 99.80% | 0.00% | 0.00% |
| slot_02 | End-to-end | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 94.73% | 0.00% | 0.00% |
| slot_02 | Retrieval-controlled | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 94.73% | 0.00% | 0.00% |
| slot_03 | End-to-end | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 95.12% | 0.00% | 0.00% |
| slot_03 | Retrieval-controlled | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 95.12% | 0.00% | 0.00% |
| slot_04 | End-to-end | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 59.18% | 0.00% | 0.00% |
| slot_04 | Retrieval-controlled | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 59.18% | 0.00% | 0.00% |
| slot_05 | End-to-end | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 91.60% | 0.00% | 0.00% |
| slot_05 | Retrieval-controlled | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 91.60% | 0.00% | 0.00% |
| slot_06 | End-to-end | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 80.47% | 0.00% | 0.00% |
| slot_06 | Retrieval-controlled | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 80.47% | 0.00% | 0.00% |
| slot_07 | End-to-end | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 29.10% | 0.00% | 0.00% |
| slot_07 | Retrieval-controlled | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 100.00% | 0.00% | 0.00% |
| slot_08 | End-to-end | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 65.62% | 0.00% | 0.00% |
| slot_08 | Retrieval-controlled | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 100.00% | 0.00% | 0.00% |
| slot_09 | End-to-end | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 54.30% | 0.00% | 0.00% |
| slot_09 | Retrieval-controlled | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 100.00% | 0.00% | 0.00% |
| slot_10 | End-to-end | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 47.27% | 0.00% | 0.00% |
| slot_10 | Retrieval-controlled | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 100.00% | 0.00% | 0.00% |
| slot_11 | End-to-end | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 43.55% | 0.00% | 0.00% |
| slot_11 | Retrieval-controlled | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 100.00% | 0.00% | 0.00% |
| slot_12 | End-to-end | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 70.90% | 0.00% | 0.00% |
| slot_12 | Retrieval-controlled | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 100.00% | 0.00% | 0.00% |

## Decisions

F1–F3 and G2–G5 use seed 501. G7 examines both paired seeds.

| Criterion | Verdict | Evidence and action |
|---|---|---|
| G0 · Causality | **PASS** | 12/12 applicable slots passed |
| G1 · Replay | **PASS** | 10/10 applicable slots passed |
| G2 · LM continuity | **PASS** | Local / full FineWeb-Edu PPL 0.8927 (limit 1.03) |
| G3 · Binding | **FAIL** | Standard 0.00%, reordered 0.00%, isolated ablation drop 0.00% |
| G4 · Interference | **UNINFORMATIVE** | Ordinary gap 0.00% below 5% |
| G5 · Revision | **FAIL** | Closure errors 0/512, stale exposures 0/512, learned joint 0.00% |
| G6 · Systems | **PASS** | Peak 7.89 GiB, final-32 forecast 10.94 GPU-h (limits 10.8 GiB and 24 GPU-h) |
| G7 · Confirmation | **FAIL** | Strongest-control gains 0.00% and 0.00%. Longer training and external comparisons remain pending. |
| F1 · Adaptive access | **FAIL** | Isolated gain 0.00%, direct 0/512 against 12.11% ceiling, upper-tail p = 1. Remove the second pass |
| F2 · Exclusion | **UNINFORMATIVE** | Ordinary gap 0.00% below 5% |
| F3 · Alternative proofs | **FAIL** | Collateral 0/512, circular 100.00%, survival 0.00%, restoration 0.00%, aliasing 0.00%. Repair revision or the validity interface |

With 0/512 errors in independent families, the one-sided 95% upper error bound is 0.58%.

## Primary paired contrasts

| Contrast | Seed 501 (95% CI) | Seed 502 (95% CI) | Pooled (95% CI) | Families | Wins / losses | Exact p | Holm p |
|---|---:|---:|---:|---:|---:|---:|---:|
| c4_rtr vs direct_ptr · f1_std | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 512 | 0 / 0 | 1 | 1 |
| c4_rtr vs direct_ptr · f1_reord | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 512 | 0 / 0 | 1 | 1 |
| c4_rtr vs direct_ptr · f1_isolated | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 512 | 0 / 0 | 1 | 1 |
| c4_rtr vs c2_fixed · f1_std | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 512 | 0 / 0 | 1 | 1 |
| c4_rtr vs c2_fixed · f1_reord | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 512 | 0 / 0 | 1 | 1 |
| c4_rtr vs c2_fixed · f1_isolated | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 512 | 0 / 0 | 1 | 1 |
| c4_rtr vs c1_diff · f2_M4 | 0.0000 [0.0000, 0.0000] | — | 0.0000 [0.0000, 0.0000] | 512 | 0 / 0 | 1 | 1 |
| c4_rtr vs c1_diff · f2_R_m | — | — | UNINFORMATIVE | — | — | — | — |
| c4_rtr vs c1_sparse · f2_M4 | 0.0000 [0.0000, 0.0000] | — | 0.0000 [0.0000, 0.0000] | 512 | 0 / 0 | 1 | 1 |
| c4_rtr vs c1_sparse · f2_R_m | — | — | UNINFORMATIVE | — | — | — | — |
| c4_rtr vs c3_loglinear · f1_std | 0.0000 [0.0000, 0.0000] | — | 0.0000 [0.0000, 0.0000] | 512 | 0 / 0 | 1 | 1 |
| c4_rtr vs c3_loglinear · f2_M4 | 0.0000 [0.0000, 0.0000] | — | 0.0000 [0.0000, 0.0000] | 512 | 0 / 0 | 1 | 1 |
| c4_rtr vs c3_loglinear · f3_learned | 0.0000 [0.0000, 0.0000] | — | 0.0000 [0.0000, 0.0000] | 512 | 0 / 0 | 1 | 1 |
| local4_swa12 vs full_causal · ppl_ratio | 0.8927 [0.8838, 0.9025] | — | 0.8927 [0.8838, 0.9025] | 16 | 16 / 0 | 3.052e-05 | 0.0004272 |

Estimates are first minus second in proportion units, except for the FineWeb PPL ratio (first divided by second). Lower PPL wins. Recovery uses the ordinary C1 sparse M5 − M4 gap. Recovery intervals condition on positive resampled gaps.

Percentile intervals use 10,000 paired family resamples (seed 501). A repeated family contributes its mean paired result across matched seeds. FineWeb uses matched validation batches. Exact two-sided sign tests omit ties. Holm correction covers all 14 contrasts.
