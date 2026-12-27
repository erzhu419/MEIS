Implemented Stage 0A v4 within the four whitelisted files. **All 761 tests pass, but the specified archive format fails the pretrained 16K oracle gate.**

### Pretrained Qwen2.5-1.5B-Instruct

Measured on RTX 3080 Ti, BF16, seed 31, 32 held-out test pairs.

| Length | Oracle | Sparse frozen | Dense | Gate |
|---|---:|---:|---:|---|
| 4K | 100% (32/32) | 37.5% | 37.5% | PASS |
| 16K | 9.375% (3/32) | 28.125% | 37.5% | FAIL |

**Root cause confirmed.** Changing only the archive delimiter back to `:\n`, while retaining the assistant `Code: ` anchor, recovered **93.75% (30/32)** at 16K in diagnostic `t242693`. I preserved your explicitly required `. Code: ` format in the implementation.

### Verification

| Check | Result |
|---|---:|
| Stage 0A CUDA pytest | 347 passed |
| Full CUDA pytest | 761 passed, 1 warning |
| 16K BF16 peak, 28 layers | 5,764,371,968 bytes |
| 16K BF16 peak, tiny | 90,692,096 bytes |
| GPU fingerprint median | 1.152 ms |
| Fingerprint extra allocation | 4,196,352 bytes |
| Zero-adapter maximum difference | 0.0 |
| Pretrained shared-prefill maximum difference on checked pairs | 0.0 |
| Resource parity and KV immutability | PASS |

All 72 gathered-attention equivalence cases passed, including backward gradients.

The cached CUDA solver passed on local PyTorch 2.8. The cluster’s PyTorch 2.5.1 lacks the compiler required by `core.cached_solve32`, so it uses the exact fallback there.

### Shortcut rates

Identical results at 4K and 16K across 256 pairs per split.

| Split | Raw last | Target last | First directive | Optimal inversion | Frequency |
|---|---:|---:|---:|---:|---:|
| Train | 50% | 50% | 50% | 25% | 50% |
| Dev | 50% | 50% | 50% | 25% | 50% |
| Test | 50% | 50% | 50% | 25% | 50% |

### File integrity

`git diff --name-only` lists exactly the four authorized files. `git diff --check` passes.

Frozen SHA-256 matches exactly.

```text
c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98
```

**Recommendation:** Restore the newline archive delimiter to meet the 85% oracle gate. The current implementation retains your specified format pending that decision.