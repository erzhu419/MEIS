# Tier-L P0 Closure Re-Audit

**Verdict: FAIL.** The original regression cases are fixed, including the Triton 3.1.0 evaluation bug. However, I reproduced two additional ledger-integrity failures that can still produce false Gate 2 confirmations.

Audit baseline: `66dc685`. No files were modified.

## 1. Remaining P0 findings

### P0-A — Contradictory collateral evidence can change the verdict

**Locations:** `remapkv/phase2_experiment.py:475–477,765–792,889–920`

`_validate_primary()` correctly reconciles paired outcomes, but does not validate the following identity used by the quality criterion.

```python
unrelated_degradation_pp == 100 * (
    unrelated_control_accuracy - unrelated_revision_accuracy
)
```

Using the actual merger with five seeds, four serial arms, 2,048 pairs and both confirmation lengths, I changed one 16K A4 shard.

| Metric | Value |
|---|---:|
| Unrelated control accuracy | 1.000 |
| Unrelated revision accuracy | 0.875 |
| Reported degradation | 0 pp |
| Correct degradation | 12.5 pp |

| Evidence | Mean degradation | Verdict |
|---|---:|---|
| Contradictory | 0 pp | `GATE2_CONFIRMED_PASS` |
| Corrected | 2.5 pp | `GATE2_CONFIRMED_STOP` |

The merger also accepted `payload_exact_accuracy=0` alongside `paired_both_correct=0.875`.

**Required closure:** Reconcile decision-critical derived metrics and enforce consistency between paired and marginal accuracies.

### P0-B — C1B evidence can still be contradictory or entirely absent

**Locations:** `remapkv/phase2_experiment.py:1260–1264,1280–1304,1640–1645,1710–1721,1808–1844`

The five independent `step0_transfer` checks are correct. Two related validation gaps remain.

| Injected inconsistency | Actual merger result |
|---|---|
| One joint-reader report has `remote_copy_exact=0`, `payload_exact_accuracy=1`, valid transfers and matching hashes | `GATE2_CONFIRMED_PASS` |
| Both lengths declare `calibrate_local=True`, `reader_warmup=False`, with zero reader warmups and no reader hashes | `GATE2_CONFIRMED_PASS` |

The first case contradicts two fields generated from the same measurement. The second bypasses the C1B requirement that the training CLI explicitly enforces.

**Required closure:** Validate identical parent remote-copy scores and enforce the joint-reader configuration prerequisites during shard validation.

## 2. Remaining P1 findings

| Finding | Evidence |
|---|---|
| **P1-A — Effective backend identity remains incomplete** | `phase2_experiment.py:232–250`, `triton_scans.py:58–75`. Hardware, Torch version, Triton version and the disable flag are correctly pinned. A simulated JIT failure selected the PyTorch fallback without changing checkpoint identity. A subsequent restart can therefore change execution backend. |
| **P1-B — Extremely small positive projection radii** | `triton_scans.py:250–259`. With `RADIUS=1e-24`, Triton 3.4.0 compiled `RADIUS²` into an FP32 zero denominator. The interpreter produced a nonfinite gradient. Triton 3.1.0 instead rejected backward compilation for this specialization. Standard radius 16 is unaffected. |

P1-1, the explicitly deferred GDN cancellation issue, is excluded from the counts.

## 3. Original finding closure matrix

| Finding | Result | Verification |
|---|---|---|
| P0-REMOTE | **PASS** | `triton_scans.py:152–154,171,186–197`. No `dirty` variable. Initial inverse and active-write refresh are correctly positioned. |
| P0-1 | **PASS** | Lines 198–209 and 250–259. Exact-radius radial derivative and inactive out-of-ball projection verified. |
| P0-2 | **PASS** | Lines 293–301. All four Gram support derivative regions verified against PyTorch autograd. |
| P0-3 | **PASS** | Lines 297–299. Inclusive mask operates on rounded `raw_inn`. |
| P0-4 | **Original cases fixed** | Undercounted, malformed and contradictory encoded outcomes rejected. P0-A remains. |
| P0-5 | **PASS** | `phase2_experiment.py:1758–1805`. Completion, seed sets, training protocol, architecture, optimizer, dtype, conventions and per-seed placement/version checks verified. |
| P0-6 | **Original cases fixed** | All five transfer arms independently checked for presence, threshold and reader hash. P0-B remains. |
| P1-2 | **PASS** | `triton_scans.py:707–708`. Zero and negative radii raise `ValueError`. |
| P1-3 | **PARTIAL** | All four requested runtime fields are present. Automatic fallback remains unpinned. |
| P1-4 | **PASS** | `phase2_experiment.py:1893–1907`. Confirmation and pilot minima, expected sets and Cartesian completeness enforced. |
| P1-5 | **PASS** | Both installed scheduler parsers accepted emitted progress. |
| P1-6 | **PASS** | Exact weight representation and custom cache exclusions verified. |
| P1-7 | **PASS** | Python, CUDA, RMSNorm, Triton, SciPy and tqdm probes verified. |
| P2-1 | **PASS** | `test_triton_and_sharding.py:124–139`. Both matrices contain negative zero and use integer reinterpretation assertions. |

Two compatibility qualifications apply:

- Direct historical rate-only `gate2()` calls retain the behavior required by frozen `test_phase2.py:1607–1625`. CLI and merger paths enforce trial-level validation. Legacy `load_prior()` diagnostics return `HOLD` with eligibility disabled.
- For inactive in-ball matrices with radii below `1e-6`, the explicit bitwise no-op requirement differs from `core.py:222` because of its denominator floor. At radius `5e-7` and incoming magnitude `3e-7`, the fused gradient is `1` while the reference gradient is `0.5`.

## 4. Triton and scheduler verification

### Triton 3.1.0 evaluation regression

I located the matching PyTorch 2.5.1+cu121 / Triton 3.1.0 environment and independently exercised the CPU-adapted interpreter regression with `L=512`, `C=16`, `D=32`, active writes and both zero and nonzero initial Grams.

| Runtime | History | Eval versus training | Maximum absolute error versus PyTorch |
|---|---|---|---:|
| Triton 3.1.0 | False | Bitwise identical | 9.54e-7 |
| Triton 3.1.0 | True | Bitwise identical | 9.54e-7 |
| Triton 3.4.0 | False | Bitwise identical | 9.54e-7 |
| Triton 3.4.0 | True | Bitwise identical | 9.54e-7 |

Both versions compiled the standard-radius evaluation, training and backward kernels through PTX for SM75 and SM86. The optimized evaluation loop carries exactly three FP32 matrices and no boolean.

All **40/40** `tl.dot` calls explicitly disable TF32.

### Scheduler

- Both `eta_tracker.parse_progress()` and `parse_progress_observation()` accepted actual CPU training output.
- All 40 simulated training progress emissions through step 2,000 parsed successfully.
- All 130 default pilot and confirmation destinations were unique.
- Weights `1`, `1.000001` and `1.0000000000000002` produced distinct residual-contention destinations and signatures.
- Custom reader-cache `.tmp` and `.lock` exclusions were retained.
- `cluster_env.sh` is executable, passes `bash -n` and rejects incompatible simulated environments.

## 5. Frozen guard

| Check | Result |
|---|---|
| Tracked frozen MEIS v1 directories | **PASS — zero changes** |
| `test_gate0_math.py` | **PASS — identical Git blob** |
| `test_benchmark_phase1.py` | **PASS — identical Git blob** |
| `test_phase2.py` | **PASS — identical Git blob** |
| `phase2_benchmark.py` | **PASS — identical SHA-256** |

```text
c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98
```

The separately versioned `boxing-gym` checkout contains two pre-existing tracked modifications dated April 23, 2026. They predate this December repair. The parent repository also retains the previously reported `phase2_models.py` and `workflow/ROADMAP.md` changes.

## 6. Verification coverage

| Verification | Result |
|---|---:|
| CPU pytest without temporary-file fixtures | 229 passed |
| Additional pytest with in-memory file operations | 54 passed |
| CUDA-dependent pytest | 64 skipped |
| Editable interpreter regression checks | 11 passed per Triton version |
| Live CUDA execution | Unavailable |

Actual remote-GPU execution, CUDA Graph replay and hardware performance remain independently unverified in this audit.

**Recommendation:** Retain the Triton fixes. Block formal confirmation until P0-A and P0-B are closed with merger-level regression tests.

P0_COUNT: 2
P1_COUNT: 2
VERDICT: FAIL