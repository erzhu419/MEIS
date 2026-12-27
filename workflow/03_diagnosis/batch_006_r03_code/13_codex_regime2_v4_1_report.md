**Stage 0A v4.1 implemented. All five requested audit findings are closed.**

| Severity | Remaining |
|---|---:|
| P0 | 0 |
| P1 | 0 |
| P2 — duplicate JSON keys | 0 |

### Pretrained Qwen2.5-1.5B-Instruct

Verified on RTX 3080 Ti, PyTorch 2.5.1+cu121, BF16, 32 test pairs per length.

| Metric | 4K | 16K |
|---|---:|---:|
| Oracle, seed 31 | **32/32 (100%)** | **30/32 (93.75%)** |
| Oracle, independent seed 32 | 32/32 | 32/32 |
| Sparse frozen, seed 31 | 6.25% | 6.25% |
| Dense frozen, seed 31 | 12.5% | 3.125% |
| Stripped evidence | 0% | 0% |
| Step-0 maximum difference | 0.0 | 0.0 |
| KV immutability | PASS | PASS |
| Verification | PASS | PASS |

### Sherman–Morrison performance

Production 16K writer input, median of five warm runs on `jtl110gpu2`.

| Operation | Cholesky | FP64 Sherman–Morrison | Speedup |
|---|---:|---:|---:|
| Forward | 485.575 ms | 47.862 ms | **10.15×** |
| Backward | 944.534 ms | 154.914 ms | **6.10×** |

Added checkpointed CUDA graph replay because eager Sherman–Morrison alone was slower than Cholesky. The first forward, including capture, took 163.106 ms.

**512-block numerical verification**

| Metric | Maximum absolute error |
|---|---:|
| FP64 inverse | 3.442e-15 |
| M | 1.788e-7 |
| G | 9.537e-7 |
| All writer parameter gradients | 2.265e-6 |
| Real Qwen prefix parameter gradients | 5.960e-8 |

All passed the requested tolerance using normalized random gradient projections. Absolute gradient error depends on loss scaling. An additional unnormalized CPU stress probe reached 7.25e-5.

### Gathered attention parity

Compared against the original `84350cf` FP32-promoted QK reference on cluster CUDA.

| Precision | Length | Changed top-4 | Page-score error | Context error |
|---|---:|---:|---:|---:|
| FP32 | 4K | 0/64 | 0 | 3.874e-7 |
| FP32 | 16K | 0/64 | 0 | 4.470e-7 |
| BF16 | 4K | 0/64 | 0 | 0.001953125 |
| BF16 | 16K | 0/64 | 0 | 0.001953125 |

### Anti-shortcut verification

Official Qwen tokenizer, **1,536 pairs** across all six panels. Each cell shows correct paired predictions out of 256.

| Heuristic | Train 4K/16K | Dev 4K/16K | Test 4K/16K |
|---|---:|---:|---:|
| First, last, target-last | 128/128 | 128/128 | 128/128 |
| Colon offset with tie fallback | 128/128 | 128/128 | 128/128 |
| Shorter or longer by characters | 128/128 | 128/128 | 128/128 |
| Shorter or longer by words | 128/128 | 128/128 | 128/128 |
| Shorter or longer by tokens | 128/128 | 128/128 | 128/128 |
| Single-world frequency | 128/128 | 128/128 | 128/128 |
| Paired frequency with first-tag fallback | 128/128 | 128/128 | 128/128 |
| Archive position | 117/102 | 98/97 | 104/108 |
| Optimal 27-mapping inversion | 64/64 | 64/64 | 64/64 |

**All shortcut thresholds passed.** All 460 entity/slot combinations passed directive-length ordering. Cross-split template overlap was zero.

I additionally balanced rejected-tag assignments to eliminate the audit's 75% cross-world frequency shortcut and clarified the answer-copy instruction to preserve oracle competence.

### CUDA tests and file integrity

| Check | Result |
|---|---:|
| Stage 0A pytest | **391 passed** |
| Full remapkv pytest | **805 passed, 1 warning** |
| Full-suite 28-layer 16K peak | 6,488,332,288 bytes |
| `git diff --check` | PASS |
| Whitelisted files changed | Exactly 4 |

The warning concerned cuBLAS context initialization. The separate analytical FLOP accounting convention remains nominal and is now documented explicitly.

Frozen SHA-256 verified exactly.

```text
c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98
```

`core.py` and `phase2_benchmark.py` remain unchanged. **No commit or push was performed.**