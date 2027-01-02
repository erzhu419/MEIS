Implemented `W1B_ISOBYTE_K8D64` on `meis-v5-hegel-attention`.

| File | Changes |
|---|---|
| `meis_v5/config.py` | Added directory dimension validation and backward-compatible serialization. |
| `meis_v5/arms.py` | Added independent projection widths, cached FP32 vectorized exhaustive margins, and `flat_top8` routing. |
| `meis_v5/train_w1b_isobyte_k8d64.py` | Added the single-arm trainer with paired initialization, RNG restoration, resume support, and locked defaults. |
| `tests/v5/test_week1b_v3.py` | Added only the requested omission field. |
| `tests/v5/test_week1b_v4.py` | Added only the requested omission field. |
| `tests/v5/test_w1b_isobyte_k8d64.py` | Added deterministic CPU coverage for all seven requested test categories. |

**Verification**

- `python3 -m py_compile` passed on all six files.
- Task diff contains exactly six files, with 602 insertions and 7 deletions.
- `_binding_vectors` is unchanged. All frozen paths remain untouched by this implementation.
- The existing `workflow/ROADMAP.md` modification and untracked workflow files were preserved.

**Pending:** The 133 existing tests and new tests await the specified `scheduleurm` dispatch to `jtl311linux`. No local pytest or training was run.