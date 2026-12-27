# Verdict — **FAIL**

**P0: 0 · P1: 5 · P2: 1**

Independently audited `52c4ebc..8c433e1` on `meis-v2-concentric-kv`.

**391 tests passed, 0 skipped**, including native CUDA tests on an RTX 4060. Additional independent probes identified six remaining findings.

## Verification table

| Check | Result | Independent evidence |
|---|---|---|
| Original direct-pilot P0 bypass | **PASS** | All six pilot arms reject failed immutability flags, insufficient standard coverage and duplicate rows. Direct and merged execution both return `INVALID`. |
| Frozen-arm coverage | **FAIL — P1** | Either frozen arm with `eval_pairs=0` and one KV check still produces `verified=True, GO` in both execution paths. |
| Contradictory verification evidence | **FAIL — P1** | Original three contradictory cases correctly return `INVALID`. However, FP32 reports declaring tolerance `0.01` and measured error `0.005` receive `GO`, exceeding the required FP32 tolerance of `1e-5`. |
| Duplicate JSON keys | **PASS** | Duplicate `verified` and nested `passed` keys return structured `INVALID`. |
| BF16 gathered attention | **FAIL — P1** | Requested production regression passes. Additional direct comparisons against `84350cf` exceed `0.01` on CPU and CUDA. |
| Nine benchmark shortcuts | **FAIL — P1** | All named legacy heuristics meet their caps. Three closely related shortcuts still exceed 55%, including a deterministic 100% rule. |
| FP64 Sherman–Morrison algebra | **PASS** | Independent FP64 inverse reconstruction error ≤ `4.44e-16`. Correct update and zero-gate behavior. |
| CUDA graph replay and fallback | **FAIL — P1** | Normal replay, storage isolation and checkpointed training pass. Retaining a short eager output before first graph capture reproducibly aborts capture on PyTorch 2.5.1 and 2.8. |
| FLOP accounting | **FAIL — P2** | Documentation now specifies nominal accounting. Executable formulas still charge full AV and every Cholesky factorization. |
| Frozen asset and whitelist | **PASS** | Exact SHA-256 match, unchanged `core.py`, exactly four authorized Python files in `8c433e1`. |

## Numerical confirmation

Direct comparison against the original `84350cf` implementation using seed 19 and the specified production geometry.

| Precision | Prefix | Changed top-4 | CPU maximum error | CUDA maximum error |
|---|---:|---:|---:|---:|
| FP32 | 4K | 0/64 | 1.19e-7 | 4.17e-7 |
| FP32 | 16K | 0/64 | 1.19e-7 | 4.77e-7 |
| BF16 | 4K | 0/64 | 0.001953 | 0.001953 |
| BF16 | 16K | 0/64 | 0.001953 | 0.001953 |

The original routing regression is closed. However, scaling queries by 2.5 produces **0.015625** BF16 context error at both production lengths. The existing one-token-prefix fixture also reaches `0.015625` against the original native BF16 AV reference.

The small-fixture test defaults to FP32 AV at [test_regime2_stage0.py:297–322](remapkv/tests/test_regime2_stage0.py#L297-L322).

## Benchmark confirmation

Using the official Qwen2.5 tokenizer, 256 pairs per split at both lengths, covering **1,536 pairs and 36,864 archive records**.

| Heuristic | Paired accuracy across six panels |
|---|---:|
| First, last, target-last | 50% |
| Colon offset | 50% |
| Shorter/longer by characters, words or Qwen tokens | 50% |
| Single-world frequency | 50% |
| Paired frequency with first-tag fallback | 50% |
| Original archive-position rule | 37.89–45.70% |
| Optimal 27-mapping inversion | 25% |
| **Word count farthest from 13** | **100%** |
| **Position-aware paired frequency** | **75%** |
| **Opposite-archive-half rule** | **60.94–64.06%** |

Cross-split code, entity, subword and template overlap were zero. Payload, sink-page and local-window leakage were zero.

The strongest residual shortcut simply selects the notice maximizing `abs(len(line.split()) - 13)`. It succeeds on **1,536/1,536 pairs** without interpreting confirmation semantics.

## Remaining implementation findings

- **P1 — Frozen coverage.** [stage0a_runner.py:482–491](remapkv/regime2/stage0a_runner.py#L482-L491) defaults to one required check for malformed or missing pair counts.
- **P1 — Verification tolerance.** [stage0a_runner.py:472–479](remapkv/regime2/stage0a_runner.py#L472-L479) accepts the BF16 tolerance ceiling independently of reported dtype.
- **P1 — CUDA capture.** [rope_adapter.py:344–415](remapkv/regime2/rope_adapter.py#L344-L415) fails when a 96-token differentiable writer output remains alive before the first 1,024-token graph invocation. Cold checkpoint wrapping also produced a saved-tensor-count mismatch. Normal runner checkpointing passed at both lengths with gradient error below `1.64e-11`.
- **P2 — FLOPs.** [rope_adapter.py:518–525](remapkv/regime2/rope_adapter.py#L518-L525) and [564–575](remapkv/regime2/rope_adapter.py#L564-L575) retain the original analytical formulas. Nominal resource parity remains valid.

## Frozen asset and commit isolation

```text
c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98
```

`git diff --check` passed. The full range contains four authorized Python files plus two separately committed Markdown files from `1a6f4de`.

**Recommendation — Block pilot acceptance pending resolution of the five P1 findings.**

All repository files remained unchanged throughout this audit.