## Wave-3.5 independent forensic audit

**Scope:** `c36fa70..9c658c8` on `meis-v3-hegel-kv`. All 11 changed files inspected. No files edited.

**Result:** One P0 under the explicitly requested zero-routing-drift criterion. No private-byte leakage, gold injection, or frozen-boundary violation identified.

### Mandatory checks

| Check | Status | Evidence |
|---|---|---|
| Frozen boundaries | PASS | All three requested `git diff --exit-code` commands returned 0 with empty output. |
| CLI defaults | PASS | Both opt-in flags default to false. The frozen frontend defaults to `legacy`. `hegelkv/train_eval.py:373,388`, `hegelkv/r6_qwen_adapter.py:702,708-710` |
| Commit SHA fallback | PASS | Git takes precedence, with environment fallback on failure or empty output. `hegelkv/train_eval.py:434-441` |
| Public address sketch | PASS | Redacted headers, completeness clipping, visibility masking and common scoring across arms. `hegelkv/executor.py:45-91,1121-1158,1329-1335`, `hegelkv/train_eval.py:226-271` |
| M1 capture safeguards | PASS | ScriptFunction bypass, disabled-pair tracking, conditional cleanup and safe retry. `hegelkv/modules/m1_hegel.py:25-88` |
| M2 equal-child routing | PASS | Raw child descriptors averaged equally. Page-weighted summaries, true counts, radii and posting guards preserved. `hegelkv/modules/m2_hegel.py:135-175,206-241,321-346` |
| M4 standalone scoring | PASS | Direct donor distance in both geometries, preserved transport, unchanged unmarked affine bridges and finite tested gradients. `hegelkv/modules/m4_hegel.py:78-89,251-295`, `hegelkv/executor.py:575-577,624-626,1568-1576` |
| FP32 trigger and routing parity | **P0** | FP32 computation is correct, but changes actual mixed-precision routing decisions. `hegelkv/executor.py:490-495,984,1395` |
| Effective write rate | PASS | Strict threshold, eligible-event denominator and population aggregation. `hegelkv/executor.py:1114-1117,1192-1196`, `hegelkv/metrics.py:52-58` |
| Pre-pruning route peak | PASS | Counts scored candidates before peer removal and destination deduplication. `hegelkv/executor.py:1351-1358,1424-1438` |
| Physical read counters | PASS | Separate attachment, group-page and fetched-page counts. `hegelkv/executor.py:1380-1384,1762-1779`, `hegelkv/metrics.py:30-39` |
| Physical edge interventions | PASS | Shared prefill and `edges.params`, including `relation_links`. Only physical eligibility changes. Labels remain evaluator-only. `hegelkv/executor.py:1483-1496,2036-2059`, `hegelkv/train_eval.py:647-664,759-771` |
| R5 paired preference sweep | PASS | Seven preferences reuse identical scenes and supervision. `hegelkv/train_eval.py:45-48,590-600,832-848` |
| R6 early exit and budget | PASS | Layer 12 capture removed in `finally`, exact `[1., page]` budget and single-page cap. `hegelkv/r6_qwen_adapter.py:181-194,237-238,269-276` |
| R6 causality and redaction | PASS | Payload masking precedes contextualization. Directive-neutral addresses remain separate. Page-local W16 binding is causal. `hegelkv/r6_qwen_adapter.py:209-228,343-346,353-389` |
| R6 auxiliary supervision | PASS | Training-only capture, no registered hooks when disabled, cleanup in `finally`, memory-conditioned scores and post-routing supervision. `hegelkv/r6_qwen_adapter.py:415-476,505-514` |
| R6 diagnostics | PASS | Correct-versus-stale margin uses evaluator-owned gold and already-scored leaves. `hegelkv/r6_qwen_adapter.py:532-546,577-586,614` |

### P0 blocker

**P0-1 — Mixed-precision routing drift**

`hegelkv/executor.py:490-495,984,1395`

The new FP32 trigger feeds the actual memory scan. I reproduced a routing and evaluation change against the complete `c36fa70` executor with identical model weights.

Reproduction used CPU BF16, one thread, B0, native R3, seed 49, four test pairs, length 1024, width 64, state dimension 32 and zero training steps.

| Observation | `c36fa70` | HEAD | HEAD with original trigger |
|---|---:|---:|---:|
| Paid page at `[6,8]` and `[7,8]` | 32 | 22 | 32 |
| Predicted class | 78 | 29 | 78 |
| Correct queries | 0/96 | 2/96 | 0/96 |

Restoring only the original trigger recovered the original routing choices and logits exactly. FP32 and FP16 agreed on this fixture.

This establishes a numerical compatibility violation. There is no evidence of label leakage.

**Required fix:** Preserve the legacy gate computation for default routing and calculate FP32 diagnostics separately. Make FP32 routing explicitly opt-in if required, and add a baseline-versus-HEAD mixed-precision route regression test.

### Non-blocking findings

| Priority | Finding | Evidence |
|---|---|---|
| P1 | Pruned valid candidates are counted as padding in aggregate telemetry. The peak is correct. The regression fixture scores two valid peers but reports zero `edge_scores`. Preserve pre-pruning counts for work accounting. | `hegelkv/executor.py:1352-1358,1430-1438,1546-1549`, `hegelkv/tests/test_w35_exec_eval.py:17-35` |
| P2 | R6 legacy training now defaults to zero weight decay. The previous AdamW invocation inherited `0.01`, affecting historical reproducibility. | `c36fa70:hegelkv/r6_qwen_adapter.py:308`, `hegelkv/r6_qwen_adapter.py:494,707` |
| P2 | Sketch lookups during reopening and additional query-token reads with `local_window < 5` are omitted from read accounting. | `hegelkv/executor.py:83-88,1194,1210-1213,1684-1686,1713` |
| P2 | M1 downcasts FP32 gates before mutation. Extremely small gates can increment write counts and versions while stored memory remains unchanged. The effective-write metric correctly excludes these cases. | `hegelkv/modules/m1_hegel.py:207`, `hegelkv/executor.py:1115-1117,1178` |

### Verification

- **Wave-3.5 tests:** 54 passed.
- **Broader read-only suite:** 494 passed, 2 skipped, 6 deselected.
- **Independent sketch probes:** All 13 arms passed leaf equality, ancestor OR, visibility masking and private-byte routing invariance across R1, R4 and R5.
- **Physical intervention probes:** Zero no-hop prediction flips across 3,118 no-hop cases.
- **R6 budget probes:** All 13 arms respected the exact synthetic single-page budget.
- **Limitations:** CPU-only execution with mocked CUDA capture and synthetic backbone coverage. Python and pytest caches were disabled. The unused PyTorch distributed RPC import was suppressed to accommodate the read-only filesystem.

VERDICT: BLOCKED_P0