Implemented and committed all five Track 3B arms on `v4/track3b-moe-curv`.

**Commit:** `0a261c5ec6a078f8fd5f1af48fcf26d09f715c73`

### Files created

- `hegelkv/v4/track3b_moe_curvature.py`
- `hegelkv/v4/run_track3b.py`
- `hegelkv/tests/test_v4_track3b.py`

### Verification

| Check | Result |
|---|---|
| Track 3B pytest suite | **17 passed** |
| Frozen M4/M5 regression tests | 80 passed, 1 CUDA-only skip |
| R3, R4, R5 CPU CLI smokes | All passed |
| JSON validity and finite metrics | Passed |
| Portal override rate | `0.0` |
| Temporary JSON cleanup | Complete |

The tiny R5 smoke returned `delta_H = 0.0`. Full training is still needed to establish a multi-mode Pareto improvement.

**Whitelist compliance:** The commit contains exactly the three requested files. Five pre-existing untracked `workflow/` files remain untouched.