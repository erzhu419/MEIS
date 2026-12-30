Fixed all **3 P0s and 2 P1s** on `exp/quotient-wormhole`.

| Issue | Verified result |
|---|---|
| P0-1 | Level-local matching preserves identical peers and weights across all levels for 25 vs 26 allocated leaves. |
| P0-2 | Both reciprocal paths score `−0.223144` with gradient `1.25`, charging exactly one toll. |
| P0-3 | Pooled active and override rates correctly return `0.600` and `0.400`. Evaluation cells remain isolated. |
| P1-1 | Both logarithm floors lowered to `1e-12`. Gradients remain finite at `2.5e-7`. |
| P1-2 | Portal destinations deduplicated per query, prioritizing highest weight and earliest ties. |

**Verification passed**
- All six files compiled successfully.
- Quotient tests — **43 passed, 24 skipped** because CUDA was unavailable.
- Multi-length R3, R4, and synthetic R6 aggregation checks passed.
- Frozen paths have zero diff against `6f627e5`.
- `git diff --check 6f627e5` passed.
- Git status contains only whitelisted code and existing workflow files.

**Repair diff:** 5 files changed, **+217 / −54** lines. `hegelkv/quotient/__init__.py` remained unchanged. No files were staged or committed.