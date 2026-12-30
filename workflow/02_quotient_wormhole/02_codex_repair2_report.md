**P0-1 fixed.** Level means now use only visible nodes in ascending order, reduced independently per row in FP64. Empty rows remain finite and gradient flow is preserved.

The seed-51 regression reproduced the original failure before the fix and now passes with bit-identical `peer_ids`, `peer_valid`, and `peer_weight` across widths 24, 25, and 29 in both normal and sham modes.

**Verification**
- `py_compile` passed.
- CPU suffix tests — 9 passed, 6 CUDA cases skipped.
- Mixed-batch and empty-row gradient checks passed.
- Frozen-path diff against `6f627e5` passed.

**Diff stat**

| File | Insertions | Deletions |
|---|---:|---:|
| `hegelkv/quotient/equivalence.py` | 7 | 1 |
| `hegelkv/tests/test_quotient_wormhole.py` | 38 | 15 |
| **Total** | **45** | **16** |

Both files were already untracked. Statistics are relative to their pre-repair contents. No frozen files were modified.