**VERDICT: PASS_P0_ZERO**

No blocking scientific defect found in the five audited files against `34558f8`.

| Severity | File:line | Concrete trigger and impact | Minimal fix |
|---|---|---|---|
| P1 | `meis_v5/train_week1b_v2.py:107,141–143,157–162,179–183` | The retained 96-update canary checkpoint captures elapsed time before its optimizer write completes. Resume silently undercounts cumulative GPU-seconds relative to the completed canary JSON. | Carry the completed canary’s elapsed time into resumed accounting. |
| P2 | `meis_v5/eval_regime_s.py:479,530` | `full_causal` always returns empty selection indices, producing `s1_selected_null_count=128` despite having no selector. Its actual false-NULL rate correctly uses decoded abstention. | Emit `None` for the inapplicable selector count. |

**Verified by inspection**

- **Directory:** Correct normalized additive formula, square `q_bucket`, public-only summaries, FP32 normalization and scoring, shared differentiable hit/miss supervision, and correct temperature clamp.
- **Header and binding:** Correct masked Pre-LN attention shared across both readers. F2/F3 skip bogus binding injection while retaining relational inspection and terminal ranking. F1 remains active.
- **Diagnostics:** `force_gold_page_only` preserves natural binding, eight-way ranking and learned NULL. F3 denominators correctly cover 128 families, 2,688 events per tier and 128 aliasing pairs.
- **Trainer:** RNG restoration, post-clip directory gradient logging, temperature logging, explicit 1,024-update dense horizon and per-arm forecast arithmetic are correct.
- **Frozen invariants:** Legacy serialization, `_binding_vectors`, loss weights, data mixture, base-240 codes, teacher routing and payload budget remain unchanged. Frozen tracked archives have zero diff.

**Limitations:** Static audit only. The directory representation meets `O(Nd/B)` storage, although `_resolve` rebuilds summaries per invocation. Runtime numerical parity remains unverified. No files modified, GPU jobs launched or tests executed.