**Batch 001 completed. Gate 0 passed, and Mode S with full Gram support passed every Gate 1 criterion across all three training seeds.**

All seven requested Python files are implemented under `remapkv/`. Both CUDA evaluation reports are saved.

## 1. Gate 0 verification

**46 tests passed in 2.73 seconds** — 14 mathematical tests and 32 benchmark and trainer tests.

| Numerical check | Maximum error | Required |
|---|---:|---:|
| FP64 WY equivalence, 256 trials | `7.11e-15` | `<1e-10` |
| FP32 WY equivalence, 256 trials | `2.38e-6` | `<1e-5` |
| Cholesky gradient | `4.37e-10` | `<1e-4` |
| Mode W gradient | `6.03e-10` | `<1e-4` |
| Mode S gradient | `1.85e-9` | `<1e-4` |
| Exact residual simulator | `7.99e-15` | `<1e-12` |
| Routing-margin identity | `2.22e-15` | `<1e-12` |

Bitwise no-ops, chronological overwrite, causal invariance, restoration, rank-one leverage, and all 768 Frobenius stability trials passed.

Separately, 4,096-step FP32 drift against the FP64 reference peaked at `3.52e-7` for M and `6.51e-5` for G.

## 2. Phase I CUDA results

The required smoke run completed in **6.74 seconds** on the RTX 4060. I also completed the full 4K evaluation with seeds `0,1,2` and 2,048 fresh pairs per seed.

| Metric | Smoke | Full Gate 1 mean | Criterion |
|---|---:|---:|---:|
| Oracle accuracy | 100% | 100% | ≥99% |
| Blind selector accuracy | 1.56% | 1.04% | ≤2% |
| Post-revision target accuracy | 100% | 100% | ≥95% |
| Stale-page selection | 0% | 0% | ≤5% |
| Paired exact-answer accuracy | 100% | 100% | ≥90% |
| Unrelated degradation | 0 pp | 0 pp | ≤2 pp |
| Correction interchange success | 100% | 100% | ≥90% |
| Mode S offset variation | 0 pp | 0 pp | ≤5 pp |
| **Gate 1** | **PASS** | **PASS** | |

All 6,144 full-evaluation pairs produced correct 32-bit answers in both worlds.

Full-evaluation telemetry included `D_target = 10.2391`, `D_collateral = 3.45e-6`, mean overwrite margin `0.9210`, and exactly zero distractor writes.

## 3. Stress findings

| Condition | Result |
|---|---:|
| Compatible global rule | 100% |
| Incompatible permutation | 50% |
| Incompatible simultaneous-swap success | 0% |
| Mode S / W double-flip restoration | 100% / 100% |
| Correlated-key unrelated probes | 74.87% |

**Two limitations remain important.**

- Mode W at `C=16` achieved only 6.25% accuracy at lag 1, with 50 pp offset variation. Its claim must remain limited to chunk-delayed remapping.
- Correlated keys exposed substantial associative interference despite perfect primary-suite performance.

The Gate 1 pass applies to Mode S under explicit Phase I factorization. The trainable projections use identity initialization, and admission receives syntactic context features. Phase II competitive performance remains untested.

## 4. Reports and scope integrity

- [CUDA smoke report](remapkv/runs/phase1_gate1/smoke_S_full.json)
- [Full three-seed Gate 1 report](remapkv/runs/phase1_gate1/gate1_S_full.json)

All newly created files are under `remapkv/`, including the requested generated JSON reports. No HOLD components were implemented.

`git status -s` still lists eight pre-existing untracked entries under `reviews/` and `workflow/`. Their combined content checksum remained unchanged throughout execution. **Zero frozen MEIS files were modified.**