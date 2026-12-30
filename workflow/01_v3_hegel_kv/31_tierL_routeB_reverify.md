# Tier-L Forensic Re-Verification — Route B

**Result: 0 open P0s, 1 residual P1, 1 residual P2.**

Both blocking findings are fixed. Eight of the ten original findings are fully resolved. The Cycle-1 report's claim that all ten are fixed is overstated.

All verification was read-only. No files were edited.

## 1. Findings matrix

| ID | Status | Verification |
|---|---|---|
| P0-1 | **FIXED** | Eligible-page activation maxima and separate unit-level diagnostic. `train_eval_kvbind_nl.py:263–291` |
| P0-2 | **FIXED** | Global writable-negative FPR, conditional FPR, threshold tuning and checkpoint scoring. `train_eval_kvbind_nl.py:224–249,299–303` |
| P1-1 | **FIXED** | Exact two-sided McNemar implementation reused in both evaluators. `diag_qwen3b_ceiling.py:285–291,350–357` |
| P1-2 | **PARTIAL** | Correct for distinct eligible evidence sessions. Chronology can collapse when the latest evidence is entirely local. |
| P1-3 | **FIXED** | Effective routing roles separated from auxiliary classification. `kvbind_nl.py:292–297,326` |
| P1-4 | **FIXED** | Nontrivial recall metrics and verified real-tokenizer history lengths. |
| P1-5 | **FIXED** | FP32 triangular solve and finite-logit safeguards across reader paths. |
| P2-1 | **FIXED** | `M_prev` snapshots exposed and independently validated. `kvbind_nl.py:241–246` |
| P2-2 | **FIXED** | Exhaustive leaf ranking explicitly distinguished from frozen B1 beam pruning. `kvbind_nl.py:400–404` |
| P2-3 | **PARTIAL** | Correct page selection and reduced budget. Short-pool telemetry differs in an edge case. |

## 2. P0 forensic verification

### P0-1 — Eligible-page no-op gate

Validation now uses the same overlap-weighted eligible-page probabilities as deployment.

The original counterexample is correctly handled.

| Measurement | Verified result |
|---|---:|
| Maximum writable-unit probability | Above threshold |
| Maximum eligible-page probability | 0 |
| `val_noop_exact_rate` | 1.0 |
| `val_unit_noop_rate` | 0.0 |
| Activated | False |
| Exclusions | Empty |
| Score deltas | Exactly zero |
| Stock-slate identity | Preserved |

All three learned arms agreed with validation across all 52 non-update episodes in the default tiny validation cohort.

### P0-2 — Global writable-negative FPR

Independent enumeration reproduced the original populations.

| Population | Units |
|---|---:|
| All writable negatives | 5,099 |
| Conditional hard negatives | 1,751 |
| Previously omitted negatives | 3,348 |

The corrected implementation includes all 5,099 negatives in global FPR and reports the conditional population separately.

All six threshold-grid entries matched an independent reference across **1,000 randomized trials**, including 689 fallback cases.

A controlled two-epoch training probe verified actual checkpoint selection.

| Epoch | Global FPR | Conditional FPR | Corrected score |
|---|---:|---:|---:|
| 1 | 0.50 | 0.00 | 0.7857 |
| 2 | 0.10 | 1.00 | 1.5667 |

The implementation selected epoch 2 with threshold 0.4. Substituting the old conditional penalty would select epoch 1.

**Both P0 findings are closed.**

## 3. Real-tokenizer cache safety

The local Qwen2.5-1.5B tokenizer was available. I verified the production defaults across all 5,120 seed-1 synthetic episodes.

| Split | Episodes | Combined token range | Eligible pages | Dropped sessions |
|---|---:|---:|---:|---:|
| Train | 4,096 | 2,103–3,153 | 23–39 | 0 |
| Validation | 512 | 2,069–3,011 | 22–37 | 0 |
| Test | 512 | 2,113–3,033 | 23–37 | 0 |

**Minimum remaining capacity was 943 tokens**, approximately 23% of the 4,096-token budget.

Additional checks confirmed:

- All 27,703 labeled sentences survived intact.
- All 5,120 questions matched their intended text.
- No missing target or latest-evidence page sets.
- All 512 validation episodes had more than 16 eligible pages.
- An intentionally insufficient token budget raised an explicit `ValueError`.
- Real CLI defaults resolve to 36–44 sessions, while tiny defaults remain 6–14.

The longest training episode contained 44 sessions and 3,153 tokens. Actual CPU BF16 feature extraction through the truncated 1.5B backbone produced 180 valid units with finite features. All three router variants completed finite forward and backward passes.

The longest validation episode also passed actual CPU FP32 feature extraction.

**P1-4 is closed.** The tested production defaults fit comfortably.

## 4. Residual findings

### P1-2 — Local evidence can shift historical chronology

**Evidence:** `diag_qwen3b_ceiling.py:132–152,200–202`

`_evidence_sessions()` removes sessions without eligible remote pages before `_role_plan()` determines their temporal positions.

A controlled example using the frozen history packer and real Qwen tokenizer reproduced the following behavior.

| Evidence | Physical page |
|---|---:|
| Initial | 17 |
| Previous | 34 |
| Latest | 51, entirely local |

Eligible remote pages were 1–42.

| Requested role | Expected anchor | Actual anchor |
|---|---:|---:|
| Initial | 17 | 17 |
| Previous | 34 | **17** |
| Current | Already local | **34** |

The previous-role oracle explicitly excluded page 34. Adding unrelated trailing conversation moved the latest evidence into the remote region and restored correct chronological selection.

**Recommended correction:** Determine temporal positions from the complete chronological evidence sequence before intersecting target sessions with remote eligibility.

This affects evaluator-oracle correctness. The learned routing and both P0 metrics remain unaffected.

### P2-3 — Short-pool telemetry discrepancy

**Evidence:** `diag_qwen3b_ceiling.py:205–214`, `replay_engine.py:363,396`, `aggregate_t5_matrix.py:119–123`

The frozen implementation first caps the requested budget at the original eligible-page count. Route B compares the final width directly against the requested `top_k`.

With six eligible pages, no exclusions and requested K=16:

| Measurement | Frozen | Route B |
|---|---:|---:|
| Selected pages | 6 | 6 |
| `k_eff` | 6 | 6 |
| `oold_short_pool` | False | **True** |

Across 561 controlled cases, page selection and effective width matched exactly. Sixteen cases exhibited this telemetry discrepancy.

Blocked-page refill is correctly eliminated, including when the surviving pool is empty.

## 5. Regression-test effectiveness

**All 12 CPU tests passed.** The filesystem checkpoint fixture used in-memory Safetensors transport to preserve the read-only requirement.

In-memory mutation testing established that the regression assertions genuinely detect the original defects.

| Reintroduced defect | Detection |
|---|---|
| Unit-level no-op measurement | Caught |
| Unit-level threshold activation | Caught |
| Conditional-only global FPR | Caught |
| Incorrect feasible threshold tie-break | Caught |
| Conditional checkpoint penalty | Caught |
| Auxiliary role rewarded during selection | Caught |
| Missing McNemar calculation | Caught |
| Collapsed three-session chronology | Caught |
| Unprotected BF16 triangular solve | Caught |
| Nonfinite reader logits | Caught |
| Missing or noncausal `M_prev` | Caught |
| Blocked-page refill | Caught |

Independent serial reconstruction of `M_prev` matched the implementation within `3.73e-8` across six chunk sizes.

Remaining coverage gaps include the isolated fallback FPR tie-break, local-only chronological evidence, already-short stock pools, and accidentally aliasing `M_prev` to `M_init`.

The supplied long-history test also checks only eight tiny-tokenizer examples. The independent real-tokenizer sweep closes that verification gap for this audit.

## 6. Frozen boundaries

At HEAD `3e3ecbc`:

- `git diff --stat HEAD -- .` returned empty.
- The frozen-path comparison against `6b63f81` returned empty.
- Exactly five untracked source files exist under `hegelkv/`, matching the whitelist.
- All five files compiled successfully in memory.
- Their content hashes remained unchanged throughout verification.

There are 35 unrelated untracked Python and shell scripts under `workflow/`. All predate the repair prompt according to filesystem modification times. Only the five whitelisted source files have later modification times.

**Frozen code boundaries pass.** Historical identity of unrelated untracked files cannot be conclusively established without a pre-repair snapshot.

## 7. Final assessment

The Cycle-1 repair successfully closes both blocking validation defects. The production cache defaults are safe across the complete tested cohort, and the regression suite contains substantive assertions.

Two nonblocking edge cases remain. Physical CUDA/SM75 execution and peak VRAM were not verified.

**Release assessment:** P0 clearance granted. Full ten-finding closure remains pending the P1-2 chronology edge case and P2-3 telemetry correction.

VERDICT: PASS_P0_ZERO