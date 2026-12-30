# Tier-L Static Forensic Audit — Wave 5

**Scope:** `6b63f81..HEAD`, both working-tree modifications, and the untracked `test_w5_r6_hier.py`.

**Method:** Static inspection exclusively. No Python, tests, training, or numerical computation executed. No files modified.

**Result:** 0 P0, 3 P1, 4 P2 findings in the combined working tree.

## 1. Frozen boundaries

| Path | Committed diff | Working-tree tracked diff |
|---|---|---|
| `remapkv/` | Zero | Zero |
| `hegelkv/interface.py` | Zero | Zero |
| `hegelkv/__init__.py` | Zero | Zero |
| `hegelkv/modules/` | Zero | Zero |

**PASS.** Untracked artifacts exist under `remapkv/runs/`, outside the requested changes.

## 2. Findings

### P0 — None in the combined working tree

**Important integration finding.** Committed `HEAD` alone contains a training blocker. `_route` accesses `self.stop_cost`, but the committed preencoded router omits that attribute. The unstaged addition of `stop_cost=0.0` at `executor.py:2259` resolves the resulting `AttributeError`. Retain this fix when committing.

### P1-1 — WY equivalence is conditional on norm clipping

`r6_kvbind_hier.py:33–42`

The triangular solve is algebraically correct. With column-oriented keys and values,

\[
L=I+\operatorname{diag}(\alpha)\operatorname{tril}(K^\top K,-1)
\]

\[
U^\top=L^{-1}\operatorname{diag}(\alpha)(V-M_0K)^\top
\]

\[
M_{\mathrm{raw}}=M_0+UK^\top
\]

This reproduces the chronological delta rule exactly in real arithmetic.

However, lines 41–42 additionally project the resulting memory onto a Frobenius-norm ball of radius 16.

For example, \(M_0=\operatorname{diag}(16,0)\), \(k=v=e_2\), and \(\alpha=0.5\) produce an unclipped result of \(\operatorname{diag}(16,0.5)\). The implementation rescales both diagonal entries.

The reference implementation in `test_w5_r6_hier.py:27–28` applies the same projection. Its equivalence assertion therefore covers the clipped recurrence only.

### P1-2 — Ambiguous `dense_macro` supervision at 512 tokens

`bench_suite.py:246–280`

With `seq_len=512` and `page=16`, the archive contains 30 pages and each region contains two pages.

The generator selects two distinct public values and randomly designates one page as the exception. Both values occur exactly once under identical record grammar.

Exchanging the default and exception values while reversing the target position preserves the observable records but changes the correct answer and evidence span.

The generated one-page span is structurally correct. The public evidence cannot uniquely identify the exception. The same defect affects the 256/8 fixture.

### P1-3 — Contradictory M4 synthetic test assertions

`tests/test_w5_r6_hier.py:114–136`

The test simultaneously requires `paired_route_acc >= 0.75` and `joint_route_peak < 6`.

For the three M4 variants in this fixture:

- Six physical pages exist, with pages 0 and 5 excluded.
- The four eligible leaves form two interior groups.
- Default beam width four retains both groups whenever the root STOP loses.
- Their next combined slate contains four leaves and two valid STOP candidates, before any lateral candidates.

Consequently, any successful final live route requires `joint_route_peak >= 6`.

Evidence comes from `r6_qwen_adapter.py:65–86,225–228`, `executor.py:589–610,673–699,1362,1434–1435,1474–1483`, and `metrics.py:85`.

The width assertion is incompatible with successful routing for all three M4 variants.

### P2 findings

| ID | Location | Finding |
|---|---|---|
| P2-1 | `train_eval.py:89–99` | No explicit root veto. A public full-archive acceptance span would authorize a root STOP. Generated R1 spans avoid this incidentally. |
| P2-2 | `bench_suite.py:250–253` | Archives containing 64–127 pages force 16-page regions and fail the eight-region requirement despite sufficient room for smaller regions. Examples include 4096/32 and 16384/128. |
| P2-3 | `executor.py:1460,2258`; `modules/m5_hegel.py:299–300` | The six tested R6 arms have stateless views. The broader CLI also accepts M5 Hegel and M6 Unified, whose allocators mutate diagnostic attributes. Universal nonmutation does not hold. |
| P2-4 | `tests/test_w5_early_stop.py:160–174` | The zero-cost regression compares current R1 `m1_vanilla` default versus explicit zero. It does not establish historical equivalence against `6b63f81` across R1–R5. |

## 3. R6-v4 verification

| Check | Result | Static evidence |
|---|---|---|
| WY algebra | Conditional PASS | Correct triangular solve before norm projection. |
| `_bind` causality | PASS | `r6_kvbind_hier.py:160–175` restricts sources to \([\max(0,t-W+1),t]\). |
| `_scan` exclusive cuts | PASS | Lines 191–208 probe `[start,t)` from unchanged pre-chunk memory. Both shells share the exclusive boundary. |
| Private-byte redaction | PASS | `r6_qwen_adapter.py:209–228` redacts contextual and lexical streams before encoding. |
| Target isolation | PASS | Public batch closes before label construction. Gold supervision enters after routing at adapter lines 543–553. |
| Preencoded visibility | PASS | `executor.py:2206–2233` masks incomplete and excluded pages before topology construction. |
| Payload isolation | PASS | Empty payload archive and call-local `no_read` hook at lines 2233–2262. |
| Router `stop_cost` | PASS | Working-tree line 2259 explicitly supplies `0.0`. |
| Requested arm dispatch | PASS | M2 Hegel and all three M4 variants are wired correctly. Euclidean dispatch sets `euclidean_bridge=True`. |
| FP32 execution | PASS | Engine lines 236–255 disable autocast around binding, normalization and scanning. WY independently disables autocast at line 33. |
| `remapkv` imports | PASS | Zero imports in `r6_kvbind_hier.py`. |

`prepare_direct_frozen_space()` intentionally initializes model parameters and configuration before routing. `forward_preencoded()` itself performs no executor mutation for the requested arms.

## 4. Early-stop verification

### Prompt and evidence integrity

All four slices use the same four-token grammar:

`QUERY_OPEN, ENTITY, REL, QUERY_CLOSE`

Query ordering is randomized. No macro/detail or density indicator appears in the prompt.

| Slice | Public | Evidence | Result |
|---|---|---|---|
| 0 — `calm_macro` | Yes | Identical pages, full region | PASS |
| 1 — `calm_detail` | No | Four private bytes | PASS |
| 2 — `dense_macro` | Yes | Single exception page | PASS with P1-2 |
| 3 — `dense_detail` | No | Four private bytes | PASS |

Four bytes occupy four tokens at the default vocabulary size and eight nibble tokens with smaller vocabularies.

### STOP authorization and evaluation isolation

- **PASS:** `_candidate_spans` requires public status, positive-length evidence and complete containment within one individual acceptance span. Adjacent spans cannot jointly authorize a straddling STOP.
- **P2-1:** Root rejection depends on the supplied evidence bounds.
- **PASS:** `executor.py:1528–1538` applies `softplus(s_other - s_stop)` exclusively during training, with positive cost and both feasible candidate classes.
- **PASS:** The evaluation sketch boost uses redacted public address headers and public query fields at `executor.py:45–91,1337–1344`. No target-dependent evaluation path was found.

STOP authorization governs route-loss supervision. Inference can still select an incorrect STOP, including on private requests.

### Sequence-length edge cases

| Sequence length | Page size | Archive pages | Region pages | Result |
|---:|---:|---:|---:|---|
| 512 | 16 | 30 | 2 | Ambiguous dense exception |
| 4096 | 16 | 254 | 16 | PASS |
| 16384 | 16 | 1022 | 16 | PASS |

`align_to` preserves the standard same-configuration public request schedule by construction. It does not synchronize independently randomized slice order.

### Native zero-cost compatibility

**Static PASS.** With `variant="native"` and `stop_cost=0.0`, the new penalty, STOP sketch boost, public STOP supervision and interior-key normalization remain inactive. No changed native forward, loss or gradient arithmetic was identified.

Runtime bit identity remains unverified under the mandatory static-only constraint.

## 5. Final disposition

The combined working tree satisfies the frozen-boundary, causal-prefix, private-redaction and evaluation-isolation checks. The principal outstanding issues are the conditional WY equivalence, ambiguous short-sequence benchmark and contradictory M4 test threshold.

The verdict applies to the combined working tree, including the unstaged router fix.

VERDICT: PASS_P0_ZERO