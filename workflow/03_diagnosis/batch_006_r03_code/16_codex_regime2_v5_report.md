Implemented Turn-8 Option A across all four whitelisted files. **Both CUDA suites pass. The pretrained composition oracle fails the screening threshold, so the pilot remains on hold.**

## 1. CUDA verification

Tested on an RTX 4060 Laptop GPU, PyTorch 2.8.0+cu128, using official Qwen2.5-1.5B-Instruct weights loaded into memory.

| Check | Result |
|---|---:|
| Stage 0A CUDA pytest | **475 passed** |
| Full remapkv CUDA pytest | **889 passed, 1 warning** |
| 28-layer 16K BF16 full-suite peak | 6,450,031,616 bytes |
| Pretrained 16K C3 training peak, 75/25 mixture | 5,179,460,096 bytes |
| Step-0 maximum logit difference, all six adapters | **0.0** |
| Hybrid zero-state static-path error | **0.0** |
| Initial dynamic/static norm ratio | 0.512654 |
| Synthetic top-4 hinge loss | 0.25 |
| Early-layer, sink and local routing gradients | **0** |

The warning concerned cuBLAS context initialization.

### Gathered multi-page oracle accuracy

| Precision | 4K maximum error | 16K maximum error |
|---|---:|---:|
| FP32 | 3.2783e-7 | 2.6822e-7 |
| BF16 | 1.9073e-6 | 1.5259e-5 |
| Page scores | 0.0 | 0.0 |

All requested numerical tolerances passed.

## 2. Pretrained oracle verification

Held-out test panel, seed 99.

| Metric | 4K, 64 pairs | 16K, 1 pair |
|---|---:|---:|
| Copy oracle | **62/64 (96.875%)** | 1/1 |
| Assisted oracle | 57/64 (89.0625%) | 1/1 |
| Composition oracle | **6/64 (9.375%)** | 0/1 |
| Sparse frozen paired | 0/64 | 0/1 |
| Dense frozen paired | 4/64 | 0/1 |
| Sparse frozen unrelated | 53/128 | 2/2 |
| Dense frozen unrelated | 53/128 | 2/2 |
| Stripped evidence | 0/128 | 0/2 |
| KV immutability | PASS | PASS |

The optimized 4K verification completed in **219.43 seconds**, reproducing every score and hash from the original 274.84-second run.

The composition oracle falls substantially below the registered 60% screening threshold. The 16K result is a single-pair sanity check.

## 3. Anti-shortcut audit

Verified 1,536 pairs and 36,864 archive records using the official Qwen tokenizer, with 256 pairs per split and length.

All 460 entity/slot combinations have **14 words, 18 Qwen tokens and colon offset 6** per notice. Both notices occupy 36 tokens together.

| Heuristic | Correct pairs per 256 across all six panels |
|---|---:|
| First, last, target-last | 128 each |
| Colon offset | 128 |
| Shorter/longer by words | 128 each |
| `abs(words - c)` for any constant | 128 |
| Shorter/longer by Qwen tokens | 128 each |
| Single-world frequency | 128 |
| Paired frequency, including first-tag fallback | 128 |
| Optimal 27-mapping inversion | 64 |

Additional seed-31 results, expressed as correct pairs out of 256.

| Panel | Shorter/longer chars | Earlier/later archive | Opposite-half rule |
|---|---:|---:|---:|
| Train 4K | 59/64 | 48/48 | 159 |
| Train 16K | 72/60 | 46/53 | 157 |
| Dev 4K | 66/64 | 53/52 | 164 |
| Dev 16K | 64/69 | 50/39 | 164 |
| Test 4K | 67/62 | 42/40 | 156 |
| Test 16K | 59/67 | 59/50 | 165 |

**Two stronger shortcuts remain.** Comparing aligned notice positions across both worlds scores 192/256 in every panel. The opposite-half rule also exceeds chance. Shared notice ordering is necessary for the requested exactly 50% paired positional tie results. I preserved that specification.

### Balanced panels

Seed 99, both production lengths, all three splits.

- Every binary factor achieves exactly **16/16** and **32/32** balance in aligned 32- and 64-pair blocks.
- All three revision slots appear in every tested block.
- Control, revision and unrelated slot frequencies are 85/85/86 in varying permutations over 256 pairs.
- Shared archive coverage is 56.25%–75%.
- Minimum intervening tokens after the directive page are 1,024 at 4K and 4,032 at 16K.

## 4. Resource accounting

| Arm | Parameters | Online FLOPs/token | 4K request FLOPs | 16K request FLOPs |
|---|---:|---:|---:|---:|
| ReMapKV | 686,485 | 1,372,672 | 53,816,576 | 83,489,792 |
| Hybrid mean | 686,513 | 1,372,672 | 53,816,576 | 83,489,792 |
| Hybrid attention | 688,049 | 1,372,672 | 66,399,488 | 133,821,440 |

C2 passes all parity requirements. C3 passes parameter and online FLOP parity.

**C3 exceeds total adapter request FLOP parity** by 23.38% at 4K and 60.28% at 16K. The required learned pooling projection adds 3,072 FLOPs per prefix token. The implementation accounts for that cost explicitly and prevents an over-budget pilot from passing.

All requested state interventions and geometry diagnostics are implemented, using the evaluation-panel mean state.

## 5. File integrity

- `git diff --check` passed.
- `git diff --name-only` contains exactly the four whitelisted files.
- `remapkv/core.py` remains unchanged.
- Frozen benchmark SHA-256 verified exactly.

```text
c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98
```

No commit, push or pilot training launch was performed.