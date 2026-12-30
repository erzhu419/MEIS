# Tier-L Re-Verify Audit — Cycle 1

**Result: FAIL — 1 unresolved P0, 0 new P0s, both P1s resolved.**

Branch `exp/quotient-wormhole` verified against `6f627e5`. No workspace files were modified.

## Verification matrix

| Check | Result | Evidence |
|---|---|---|
| P0-1 — Masked suffix invariance | **FAIL** | Level-local scheduling corrected, but FP32 centering remains width-dependent. |
| P0-2 — Reciprocal toll | PASS | Both paths scored `−0.22314353` with gradient `1.25`. Distinct penalties preserved. |
| P0-3 — Pooled counters | PASS | Correct rates `0.600` and `0.400`. Diagnostic prefixes, interchange and R6 warm-up excluded correctly. |
| P1-1 — Small weights | PASS | Finite gradients at `2.5e-7`, including `4e6` per logarithm. |
| P1-2 — Portal deduplication | PASS | Highest-weight offer retained, earliest ties preserved, independent queries isolated. |
| Zero `+log 2` inflation | PASS | Maximum-based scoring verified. |
| `prepend` and `pack` safety | PASS | Actual executor verified with `top_pages=4`. |
| Existing arms | PASS | All 13 original arms matched baseline regression probes. |
| Off-mode restoration | PASS | Both `finally` paths passed injected replay exceptions. |
| Frozen paths | PASS | Zero diff and zero untracked files across all five protected paths. |

## Remaining blocker

### P0-1 — FP32 centering still changes visible equivalence classes

**Location:** `hegelkv/quotient/equivalence.py:139`

The corrected level-local schedule at lines 95–97 passes the original 25-versus-26 regression. However, the following reduction still depends on allocated width.

```python
delta = key - key.sum(1, keepdim=True) / count.clamp_min(1)[..., None]
```

Appending masked zeros changes FP32 reduction grouping. The resulting rounding difference can change discrete peer selection.

**Independently reproduced on CPU** with `state_dim=16`, `degree=2`, identity directory projection, seed 51 and 24 unchanged visible leaves.

| Measurement | 25 allocated | 29 allocated |
|---|---|---|
| Visible parent keys | Identical | Identical |
| Parent equivalence classes | `(0,1), (2,3)` | `(0,2,3)` |
| Parent 1 peer | `0` | None |
| Parent 1 weight | `0.97340208` | `0` |
| Glued page ordinals | `0–3` | None |
| Active nodes | `22/32` | `21/32` |

The maximum parent-mean difference was only `2.98e-8`, yet four valid glued offers disappeared. Sham mode also failed.

An in-memory control reducing over the same six visible parents restored bit-identical peers, weights and proposals across every level.

**Minimal surgical fix:** Use a deterministic, visible-only per-row and per-level reduction whose summation order is independent of masked allocation width. Add a near-tie regression covering 25 versus 29 allocated leaves.

## Test evidence

- **221 tests passed**, including all 67 quotient CPU and CUDA cases.
- Five artifact-writing tests were excluded to preserve read-only scope.
- Multi-length R3, R4 and synthetic R6 counter-isolation probes passed.
- `git diff --check 6f627e5` passed.
- Protected-path diff returned exit code `0`.

The remaining P0 is reproducible despite the passing regression suite.

VERDICT: FAIL_P0_1