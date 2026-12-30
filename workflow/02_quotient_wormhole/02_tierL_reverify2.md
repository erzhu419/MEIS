## Tier-L final re-verification

**The original FP32 centering defect is resolved. One new P0 remains.**

| Check | Result |
|---|---|
| Seed 51, widths 24/25/29, normal and sham | PASS |
| Bit-identical visible peers, validity and weights across all four levels | PASS for seed 51 |
| Mixed-batch and empty-row gradients, CPU and CUDA | PASS |
| Quotient regression suite | 69 passed |
| All five frozen paths against `6f627e5` | PASS — zero diff and zero untracked files |

### P0 — Width-dependent FP32 sigmoid changes sham routing

**Location:** `hegelkv/quotient/equivalence.py:173–176`

An independent CPU near-tie probe produced identical sigmoid inputs but different FP32 outputs, reversing sham peer ordering.

| Allocated leaves | Parent 3 local peers | Glued pages |
|---|---|---|
| 24 | `[1, 2]` | 4–7 |
| 25 | `[1, 2]` | 4–7 |
| 29 | `[2, 1]` | 8–11 |
| 29 with an additional empty row | `[1, 2]` | 4–7 |

This violates both masked-width invariance and batch-row independence.

**Reproduction fixture** using the existing identity projection, `state_dim=16`, `degree=2`, and sham mode:

```python
parents = torch.zeros(6, 16)
parents[3:, 0] = 1
parents[1, :2] = torch.tensor([0.80000085, 0.5999989])
parents[2, :2] = torch.tensor([0.80000097, -0.5999987])
parents[0] = -3 * parents[3] - parents[1] - parents[2]
leaves = parents.repeat_interleave(4, 0)[None]
```

**Minimal fix:** Compute sigmoid independently over each row’s packed valid logits, then scatter weights back. An in-memory control restored identical peers, weights and proposals across all tested widths and batch compositions while preserving gradient checks.

No workspace files were modified.

VERDICT: FAIL_P0_1