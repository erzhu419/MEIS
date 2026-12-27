# Batch 002 implemented — ready for forensic audit

**116/116 tests passed. Both six-arm CUDA smoke runs completed successfully. Gate 2 remains HOLD.** The multi-seed pilot was not launched.

## 1. Implementation

Created all four whitelisted files.

| File | Implementation |
|---|---|
| [phase2_benchmark.py](remapkv/phase2_benchmark.py) | Raw-token counterfactual generator, XOR modalities, seven evaluation slices, 4K/16K scaling |
| [phase2_models.py](remapkv/phase2_models.py) | Six architectures, shared sparse reader, recurrent mixers, interventions, checkpointing and cached decoding |
| [phase2_experiment.py](remapkv/phase2_experiment.py) | Fair training, evaluation, CUDA profiling, paired-seed confidence intervals and Gate 2 decisions |
| [test_phase2.py](remapkv/tests/test_phase2.py) | 39 deterministic verification tests |

The [Gated DeltaNet recurrence](https://arxiv.org/pdf/2412.06464) was independently checked against a token-by-token reference. Additional tests cover Mode S equivalence, chronological slot overwrites and intervention isolation.

## 2. Verification results

| Verification | Result |
|---|---:|
| Existing Batch 001 tests | 77/77 PASS |
| New Batch 002 tests | 39/39 PASS |
| **Full pytest suite** | **116 passed, 0 failed, 0 skipped** |
| Pytest runtime | 23.45 s |
| Standard revision CUDA smoke | 38.83 s |
| Residual contention CUDA smoke | 37.72 s |
| **Combined smoke runtime** | **76.55 s** |

One existing CUDA test emitted a nonfatal PyTorch context-initialization warning.

## 3. Resource parity

Measured using the standard-revision configuration at 4,096 tokens, 128 archive pages and FP32.

| Arm | Parameters | State floats/head | State bytes | Bytes/token | Recurrent / sparse stages |
|---|---:|---:|---:|---:|---:|
| A0 | 539,008 | 0 | 0 | 2,025,472 | 0 / 1 |
| A1 | 606,509 | 1,024 | 16,384 | 2,314,932 | 1 / 1, parallel |
| A2 | 540,973 | 1,024 | 16,384 | 1,921,716 | 1 / 1 |
| A3 | 541,090 | 2,048 | 32,768 | 1,947,392 | 1 / 1 |
| **A4** | **541,090** | **2,048** | **32,768** | **1,947,392** | **1 / 1** |
| A7 | 556,933 | 2,048 | 32,768 | 2,001,940 | 1 / 1 |

- **Eligible serial-arm parameter spread is 2.95%**, within the requested ±8%.
- A3 and A4 have identical parameter counts, module structures and initial state dictionaries.
- A7 matches A4's recurrent matrix capacity exactly.
- Every arm uses 512 metadata bytes per page and 81,920 remote-read bytes per decode token at 4K.
- The residual-contention head adds 8,256 parameters uniformly.

Bytes/token represents logical model and cache reads. The ledger separately accounts for convolution history, factorization workspace and pending WY inputs. Hardware memory transactions were not measured.

## 4. CUDA performance and memory

Real cached single-token decoding on the RTX 4060 Laptop GPU, using batch size 1, 16 warmup tokens and 16 timed tokens per smoke run.

| Arm | Standard ms/token | Contention ms/token | 16K forward/backward peak MiB |
|---|---:|---:|---:|
| A0 | 1.937 | 1.987 | 483.61 |
| A1 | 3.068 | 3.154 | 795.63 |
| A2 | 2.407 | 2.458 | 614.75 |
| A3 | 2.973 | 2.882 | 532.72 |
| **A4** | **2.809** | **2.913** | **532.72** |
| A7 | 2.553 | 2.677 | 598.31 |

**Memory verification passed.**

- Maximum 4K smoke training/evaluation allocation was **536.46 MiB**.
- Maximum 4K cached decode allocation was **22.39 MiB**.
- Maximum 16K single-pair forward/backward allocation was **795.63 MiB**.
- All six arms produced finite gradients at 16K, and their cached final-token predictions matched full forward evaluation.

These figures measure peak PyTorch allocations under the tested batch configurations.

## 5. Early directional smoke signals

Both regimes used one seed, two optimizer updates, 16 primary evaluation pairs and identical `route_only` supervision.

| Arm | Standard page accuracy, step 0 → trained | Contention page accuracy, trained |
|---|---:|---:|
| A0 | 6.25% → 6.25% | 0% |
| A1 | 6.25% → 6.25% | 0% |
| A2 | 6.25% → 12.50% | 0% |
| A3 | 6.25% → 0% | 0% |
| A4 | 6.25% → 0% | 0% |
| A7 | 6.25% → 0% | 0% |

All arms recorded zero exact 32-bit payload matches. Local-probe accuracy was also zero after the two smoke updates.

The intervention telemetry provides an encouraging implementation-level check.

- A3's post-fork KV swap changed payload logits while preserving routing logits.
- A4's post-fork KV swap produced exactly zero change on the distant-fork episodes, consistent with its isolated residual path.
- A4's recurrent-state and address-correction swaps produced measurable routing changes.
- A4's standard-revision \(D_{\text{target}}=2.17\times10^{-8}\) and \(D_{\text{collateral}}=2.20\times10^{-8}\) show no learned selectivity yet.

**There is no evidence of architectural advantage from this smoke sample.** A4 was slower than A2 and A7 in both short decode measurements. Competitive conclusions require the paired-seed pilot.

## 6. Saved ledgers

- [Standard revision smoke JSON](remapkv/runs/phase2_gate2/smoke_standard_revision_route_only_4096.json)
- [Residual contention smoke JSON](remapkv/runs/phase2_gate2/smoke_residual_contention_route_only_4096.json)

Both contain resource profiles, step-0 and trained metrics, interventions, stress slices, key-geometry diagnostics, CUDA measurements and explicit Gate 2 HOLD decisions.

## 7. Scope integrity

`git diff --exit-code 25597d1` returned clean.

- Zero modifications to Batch 001 core or tests.
- Zero modifications to frozen MEIS v1 files.
- Exactly four new Python files and two smoke JSON files.
- Pre-existing untracked `reviews/` and `workflow/` entries remain untouched.
- All deferred architectures and Regime 2 remain on HOLD.

**Final disposition — Batch 002 engineering verification PASS. Gate 2 empirical verdict HOLD pending the Tier-L read-only forensic audit and authorized pilot.**