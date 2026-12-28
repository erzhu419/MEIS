# Turn-11 Stage A — Independent Delta Re-Audit

**Six findings are fully closed. Two remain open under the requested acceptance criteria.** The audit was read-only.

## Outstanding findings

### P0-01 — Partial closure

The original deterministic shortcut is eliminated. `nope_router_runner.py:310–324` correctly exchanges both non-initial alternatives.

The new regression at `test_nope_router.py:415–444` establishes exactly 50% maximum accuracy for unordered vault observations. However, `frozenset` discards clause order.

An independent order-only predictor chooses the earlier directive unless the queried project appears last in the initial bindings, then selects the first mentioned vault. It ignores directive entity names and verb polarity.

| Qwen tokenizer, 16K dev, runner seed 81 | Updated-target accuracy |
|---|---:|
| 8 quartets | **36/64 (56.25%)** |
| 64 quartets | 164/512 (32.03%) |
| 128 quartets | 288/1,024 (28.13%) |

This is a finite-panel imbalance. No systematic 100% shortcut was reproduced. The requested absolute 50% guarantee remains unproven.

### P1-01 — Numerical closure, performance regression

`nope_router.py:58–75` promotes the recurrence and WY solve to FP64 internally.

The exact correlated-key counterexample passed independently.

| Maximum absolute error | CPU | CUDA |
|---|---:|---:|
| M | 0 | 0 |
| G | 0 | 0 |
| Decay gradient | 0 | 0 |

All six input gradients remained finite and within tolerance.

However, median 4K A2 writer forward-plus-backward timings over ten alternating rounds showed a slowdown against the reconstructed FP32 implementation.

| Device | FP32 baseline | Current | Increase |
|---|---:|---:|---:|
| CPU | 443.00 ms | 486.70 ms | 9.9% |
| CUDA RTX 4060 | 272.20 ms | 294.54 ms | 8.2% |

The no-slowdown requirement fails.

## Remaining findings

| ID | Result | Verification |
|---|---|---|
| P1-02 | PASS | Informative exchange counts, conditional rates and null handling across all three endpoints |
| P1-03 | PASS | Explicit page-granular isolation metadata, documentation and runtime assertions |
| P1-04 | PASS | Separate control/revision preservation in evaluation and validation, including asymmetric regression |
| P1-05 | PASS | SHA-256 matches actual ordered training draws |
| P1-06 | PASS | Validation CE components and all six per-arm timing fields |
| P1-07 | PASS | Unmocked tiny-model runs confirmed identical calibration and checkpoint hashes across legacy and 16K crossed transfer, including distinct best and final checkpoints |

## Integrity and tests

- **Frozen files:** All five SHA-256 hashes match the original audit and HEAD `fc57b7c7dfd2705830eab300b08feba0c00e9492`.
- **Git diff:** Empty for all five frozen files.
- **Requested pytest:** **107 passed in 8.37s**, with CPU and CUDA parametrizations enabled.
- **Workspace:** No repository files modified.

**Verdict: FAIL**  
**P0: 1**  
**P1: 1**  
**P2: 0**