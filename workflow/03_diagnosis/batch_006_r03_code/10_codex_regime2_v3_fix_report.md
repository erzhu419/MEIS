## Stage 0A v3 — PASS

All audited findings are resolved. **669/669 tests passed**, including all 571 baseline tests and 98 additional regression cases.

### Fixes implemented

- **P0** — Fail-closed merge with production settings, verification coverage, oracle competence, and sparse headroom enforcement.
- **P1** — Full trained KV check coverage, unrelated preservation consistency, and Fréchet probability bounds.
- **P2** — Malformed or missing shard metadata returns structured `INVALID` results.
- **Benchmark** — Three-slot orthogonal construction eliminates the 100% rejected-tag inversion shortcut.

### Test results

| Suite | Passed | Failed | Skipped | Duration |
|---|---:|---:|---:|---:|
| Stage 0A | 255 | 0 | 0 | 17.37s |
| Full `remapkv` | **669** | **0** | **0** | 245.18s |

Both suites ran with CUDA on the WSL RTX 4060 using the repository’s Python 3.10 fallback. The full suite emitted one non-failing PyTorch cuBLAS initialization warning.

### Shortcut accuracy

Measured across 256 consecutive pairs per split. Results were identical at 256, 4,096, and 16,384 tokens.

| Heuristic | Train | Dev | Test | Limit |
|---|---:|---:|---:|---:|
| Raw last tag | 50% | 50% | 50% | ≤55% |
| Target-only last tag | 50% | 50% | 50% | ≤55% |
| First directive tag | 50% | 50% | 50% | ≤55% |
| Optimal rejected-tag inversion | **25%** | **25%** | **25%** | ≤30% |
| Paired tag-frequency multiset | 50% | 50% | 50% | ≤55% |

All 27 rejected-tag mappings were evaluated. The optimum was 64/256 paired hits. Zero directive contradictions were observed.

### Integrity checks

**Frozen SHA-256 — PASS**

`c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`

**Whitelist — PASS**

`git diff --name-only` returned exactly:

```text
remapkv/regime2/stage0a_benchmark.py
remapkv/regime2/stage0a_runner.py
remapkv/tests/test_regime2_stage0.py
```

`git diff --check` passed. No forbidden files were modified. No commit or push was performed.