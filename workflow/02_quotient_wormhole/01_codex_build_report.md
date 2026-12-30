Implemented `m4_quotient_glued` and `m4_quotient_portal` on `exp/quotient-wormhole`.

Both arms include causal level-centered partitioning, bounded eight-peer probing, disjoint equivalence classes, differentiable confidence weights, frontier deduplication, sham controls, and automatic `quotient_off` evaluation for R3, R4, and R6.

The implementation preserves vanilla’s learned STOP slot and original Poincaré query update. Unit-weight peers achieve exact zero-distance scoring. Learned confidence weights retain the specified logarithmic penalty.

### Verification

- All six files passed `py_compile`.
- Frozen boundaries have **zero diff against `6f627e5`**.
- `git diff --check` passed.
- Targeted in-memory checks confirmed checkpoint compatibility and finite, nonzero quotient gradients.
- No pytest suites or training were run.

### Exact diff stats

| File | Added | Removed |
|---|---:|---:|
| `quotient/__init__.py` | 6 | 0 |
| `quotient/equivalence.py` | 165 | 0 |
| `quotient/m4_quotient.py` | 259 | 0 |
| `tests/test_quotient_wormhole.py` | 440 | 0 |
| `train_eval.py` | 47 | 9 |
| `r6_qwen_adapter.py` | 19 | 1 |
| **Total** | **936** | **10** |

Only the six whitelisted files were changed by this build. Git also reports nine untracked workflow files, including seven present initially and two that appeared during implementation. All were left untouched.

**Ready for CUDA pytest on `jtl311linux`.**