Implemented and committed **MEIS v4 Track 3A** on `v4/track3a-pde-m1`.

**Commit:** `9199d721538f386b69517b01259eacb20108861a`

### Files created
- `hegelkv/v4/track3a_pde_multishell.py`
- `hegelkv/v4/run_track3a.py`
- `hegelkv/tests/test_v4_track3a.py`

### Verification
- **29 pytest tests passed.**
- Both requested CLI smokes passed with finite, valid JSON. Temporary files removed.
- All six arms passed forward/backward and gradient checks.

### Additional benchmark

`pde_4shell_aufhebung` — 400 training steps, 256 evaluation episodes per length, CPU, seed 0.

| Metric | 4K | 16K | 32K |
|---|---:|---:|---:|
| Overall accuracy | 98.63% | 98.44% | 98.54% |
| Global rules | 100% | 100% | 100% |
| Regime A recovery | 99.42% | 98.84% | 98.84% |
| Stay in B | 100% | 100% | 100% |
| Unrelated facts | 100% | 99.40% | 99.40% |

Global accuracy drift was **0 percentage points**. GPU execution remains unverified.

The commit contains exactly the three whitelisted files. Five pre-existing untracked `workflow/` files remain untouched.