Implemented all three fused Triton scans, bounded eval caching, atomic checkpoints and resume, verified reader caching, shard merging, and cluster launchers. **No commits made.**

## Verification

- **292 tests passed, zero skips**, including all 249 existing tests and 43 new tests. Runtime was 145.66 seconds.
- All 40 `tl.dot` calls explicitly use `allow_tf32=False`.
- CUDA Graph replay, single-token decode dispatch, donor swaps, and interrupted training resume passed.
- Both seed-0 reader warmups and cache reloads reproduced the archived Stage 4B hashes exactly.
- Frozen benchmark SHA-256 remains `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`.

## RTX 4060 benchmark

Measured using `/usr/bin/python3 remapkv/scripts/bench_triton_speedup.py` with PyTorch 2.8.0+cu128 and Triton 3.4.0.

### 4K B=4 — CUDA Graph training

| Arm | Reference ms | Triton ms | Speedup | Peak MiB, before → after |
|---|---:|---:|---:|---:|
| A2 | 114.190 | 33.551 | **3.404×** | 865.8 → 681.4 |
| A3 | 194.785 | 37.392 | **5.209×** | 959.8 → 696.8 |
| A4 | 194.375 | 36.746 | **5.290×** | 959.5 → 696.6 |
| A7 | 201.443 | 42.729 | **4.714×** | 3559.7 → 727.7 |

### 4K B=4 — CUDA Graph evaluation

| Arm | Reference ms | Triton ms | Speedup | Peak MiB, before → after |
|---|---:|---:|---:|---:|
| A2 | 22.378 | 8.169 | **2.740×** | 197.4 → 214.2 |
| A3 | 48.736 | 12.222 | **3.988×** | 228.3 → 260.3 |
| A4 | 48.849 | 12.186 | **4.009×** | 228.3 → 260.3 |
| A7 | 40.327 | 12.328 | **3.271×** | 212.5 → 260.9 |

### 16K B=1 — Eager training

| Arm | Reference ms | Triton ms | Speedup | Peak MiB, before → after |
|---|---:|---:|---:|---:|
| A2 | 4101.918 | 48.933 | **83.828×** | 652.1 → 698.1 |
| A3 | 9169.194 | 63.797 | **143.725×** | 653.0 → 713.3 |
| A4 | 8459.118 | 63.277 | **133.683×** | 652.7 → 713.1 |
| A7 | 2894.704 | 82.284 | **35.179×** | 668.3 → 744.3 |

The benchmark used fresh matched-η1 weights, fixed primary batches, three excluded warmups, ten measured 4K steps and five measured 16K steps. Training includes Path C backward, gradient clipping and fused AdamW. The 16K speedups include eliminating checkpoint recomputation. Eval and 16K peak allocations increased modestly.

## Equivalence and portability

Across all eight full-model training comparisons at 4K and 16K, loss differences were exactly zero. Maximum absolute parameter-gradient difference was `4.77e-7`, with maximum relative L2 difference `1.52e-7`.

I preserved PyTorch’s `clamp_min` derivative at exactly zero support because a strict positive-only mask discarded the gradient to a differentiable initial Gram matrix.

Runtime checks passed locally with Triton 3.0, 3.1 and 3.4. All 72 offline compilation checks targeting SM75 and SM86 succeeded. **Remote GPU execution and long-run training equivalence remain unverified.** FP32 reduction order can still produce rounding differences.

## Cluster readiness

The manifest generator produces 30 pilot jobs and 50 confirmation jobs per length. It pairs arms by seed and hardware, with a configurable 6,400 MiB reservation to discourage competing latency measurements.

```bash
/usr/bin/python3 remapkv/scripts/build_pilot_manifest.py \
  --pilot --out /tmp/remapkv_pilot.jsonl
```

No cluster jobs were submitted.

## Workspace audit

My changes are confined to seven whitelisted files. All frozen files and existing tests have zero diff. `git diff --check` passed.

An unrelated change to `workflow/ROADMAP.md` appeared during execution and remains visible in the repository-wide diff. I left it untouched. HEAD remains `66dc685`.