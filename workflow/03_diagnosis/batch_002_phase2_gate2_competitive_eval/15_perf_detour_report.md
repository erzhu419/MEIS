## Batch 002 performance detour — PASS

All requested optimizations are implemented. **188 tests passed, 0 failed, 0 skipped.** Both 4K CUDA smoke ledgers were regenerated. No full pilot or confirmation run was launched.

### 1. Implementation

- [phase2_models.py](remapkv/phase2_models.py) — Nonpersistent identity buffer and revised checkpoint thresholds.
- [phase2_experiment.py](remapkv/phase2_experiment.py) — Fused CUDA AdamW, query-count-bucketed training graphs, inference graphs preserving key-geometry observations, sweep deduplication, `--no-cuda-graph`, and `--sweep-pairs`.
- [test_phase2.py](remapkv/tests/test_phase2.py) — 16 CUDA equivalence cases, sweep coverage, CLI validation, and buffer persistence checks.

Training graphs share temporary storage across serial, independent replays following [PyTorch's CUDA graph guidance](https://docs.pytorch.org/docs/main/notes/cuda.html#sharing-memory-across-captures). This reduced A7's four-pair peak reserved memory from 10,954 MiB during initial testing to **7,264 MiB**.

### 2. Measured 4K CUDA performance

Hardware: RTX 4060 Laptop GPU, 8 GiB, PyTorch 2.8.0+cu128. Measurements used `standard_revision`, `route_only`, and synchronized wall-clock timing.

All training columns are milliseconds per step. The 50-step averages include graph capture, warmups, and three eager gradient diagnostics.

| Arm | Before | 50 steps B=1 | Steady B=1 | 50 steps B=4 | Steady B=4 | PRIMARY 512 pairs |
|---|---:|---:|---:|---:|---:|---:|
| A0 | — | 14.2 | 8.2 | 43.1 | 36.2 | 2.27 s |
| A1 | — | 210.8 | 67.2 | 286.3 | 144.1 | 4.35 s |
| A2 | 1,015 | 228.1 | 63.5 | 295.0 | 125.2 | 3.26 s |
| A3 | — | 542.4 | 155.6 | 608.0 | 216.8 | 6.17 s |
| A4 | 2,439 | 538.1 | 151.8 | 614.6 | 223.9 | 6.07 s |
| A7 | 723 | 229.9 | 73.1 | 379.7 | 212.1 | 6.05 s |

The supplied eager baselines yield the following steady-state speedups.

| Arm | Speedup | Projected 1,000-step training, B=1 |
|---|---:|---:|
| A2 | **15.98×** | 71.74 s |
| A4 | **16.07×** | 171.07 s |
| A7 | **9.90×** | 80.91 s |

**A4 falls from 40.6 minutes to approximately 2 minutes 51 seconds per training seed**, comfortably below the 20-minute threshold.

### 3. Full offset-and-lag sweeps

Measured with `--sweep-pairs 8`.

| Arm | C=1 | C=4 | C=16 | C=32 | Total pairs | Wall-clock |
|---|---:|---:|---:|---:|---:|---:|
| A2 | — | — | 128 | — | 1,024 | **6.52 s** |
| A4 | 8 | 32 | 128 | 256 | 3,392 | **57.75 s** |

Every required offset and lag was verified. A4's sweep workload decreased from 65,536 to 3,392 pairs, a **94.82% reduction**. Other stress slices retain their original budgets.

### 4. Projected six-arm, three-seed pilot

| Training pairs | Evaluation pairs | One regime | Both regimes |
|---:|---:|---:|---:|
| **1** | **2,048** | **1:07:10** | **2:14:20** |
| 1 | 512 | 0:48:04 | 1:36:08 |
| 4 | 2,048 | 1:29:11 | 2:58:22 |
| 4 | 512 | 1:10:05 | 2:20:10 |

Times are projected hours, minutes, and seconds. The first row uses the default pilot configuration.

The projection charges graph setup once using the measured 50-step duration plus 950 steady-state steps. It includes initial evaluation, final swapped evaluation, intervention controls, ordinary stress slices, sweeps, and decode profiling.

Swapped evaluation and ordinary stress costs were extrapolated from 64-pair measurements. A3 uses A4's measured sweep duration, and the remaining unmeasured sweeps use their corresponding inference throughput. Both-regime estimates assume comparable timing across regimes. Actual pilot runtime remains unverified.

### 5. Equivalence and smoke verification

| Verification | Result |
|---|---|
| Full pytest suite | **188 passed, 0 failed, 0 skipped**, 183.89 s |
| CUDA equivalence matrix | **16/16 passed** |
| Maximum parameter difference | `< 1e-4` |
| Maximum training loss difference | `< 1e-4` |
| Evaluation metric difference | `< 1e-5` |
| A3/A4 persistent state keys | Exact match |
| All six arms' parameter counts and resource profiles | Unchanged |
| Legacy `load_prior()` configuration | Compatible |

The equivalence tests use 512-token episodes with deterministic CUDA reductions and a test-specific schedule that exercises repeated `Q=2` and `Q=4` graph replays within 12 steps. The performance canaries and regenerated smokes use 4,096 tokens.

One existing Phase I test emitted a cuBLAS context initialization warning.

| Regenerated ledger | Duration | Gate 2 |
|---|---:|---|
| [Standard revision](remapkv/runs/phase2_gate2/smoke_standard_revision_route_only_4096.json) | 43.69 s | HOLD |
| [Residual contention](remapkv/runs/phase2_gate2/smoke_residual_contention_route_only_4096.json) | 44.35 s | HOLD |

Both ledgers preserved their original untrained metrics exactly. The largest numerical difference across compared training and evaluation values was `3.82e-6`.

### 6. Anti-drift verification

SHA-256 snapshots of all 832 tracked and nonignored untracked files confirmed exactly five changed files, all whitelisted.

- Batch 001 — **9/9 unchanged**
- Frozen MEIS v1 — **741/741 unchanged**
- `git status --short` — unchanged entry list
- `phase2_benchmark.py` SHA-256 — unchanged

```text
c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98
```

**Detour complete. Gate 2 remains HOLD pending competitive pilot evidence.**