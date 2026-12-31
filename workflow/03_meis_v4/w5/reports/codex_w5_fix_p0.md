**P0 and all three P1 fixes applied and verified.**

- BRIGHT gate and BM25 ranking share one A3 token-weight map with per-page consistency checks.
- KU confirmation defaults to seed 611, and S2 preserves W4 physical selection order.
- Unchecked permutation rows report `None`, with checked-world counts.
- Incomplete latency panels return `PENDING`.

### Verification

| Check | Result |
|---|---|
| Requested pytest suite | **118 passed** |
| Additional gate tests | **24 passed** |
| BRIGHT token discrepancies | **49/749 → 0/749** |
| Robotics Q13 | **4/32, Weak, E2 activated** |
| Robotics Q88 peak | **16410** |
| Maximum page-score discrepancy on Q13/Q88 | **7.11e-15** |
| Protected mainline and W3/W4 | **0 diff** |

### Diff summary

Compared with the original worktree contents.

```text
 hegelkv/v4/w5/postings.py                 | 26
 hegelkv/v4/w5/run_t9c_bright.py           | 48
 hegelkv/v4/w5/run_t9a_sparse.py           | 11
 hegelkv/v4/w5/run_t9b_serving.py          |  8
 workflow/03_meis_v4/w5/aggregate_wave5.py | 12
 tests/v4/w5/test_w5_postings.py           | 16
 tests/v4/w5/test_w5_t9c_agg.py            | 50
 tests/v4/w5/test_w5_t9b.py                |  2
 8 files changed, 140 insertions(+), 33 deletions(-)
```

All eight files were already untracked. Consequently, literal `git diff --stat` shows only the pre-existing `.gitignore` change, which I left untouched.

```text
 .gitignore | 1 +
 1 file changed, 1 insertion(+)
```

HEAD remains `4bf76e5`. No staging, commit, or push.
