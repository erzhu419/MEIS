# Tier-L Read-Only Audit — Turn-5 Harness

**Verdict: FAIL.** I reproduced two false-confirmation paths in direct `gate2()` calls and one plateau boundary defect. The shard merger and prior-loading paths correctly reject the corresponding invalid evidence.

**Baseline:** `6c9a17b07e7a951b4ddcac7fc6c40929b2b99d6c`  
**Scope:** All five modified files, 798 insertions and 75 deletions.  
**Workspace:** No files modified. No scheduler jobs submitted.

## 1. P0 findings

### P0-1 — Missing C1B evidence can still produce confirmed PASS

[phase2_experiment.py:958–973](remapkv/phase2_experiment.py#L958)

`_gate_protocol_error()` checks configuration dictionaries when supplied and rejects explicitly false run flags. Missing flags pass its checks when `arguments=None`. Direct `gate2()` also does not verify reader hashes.

I reproduced this using five seeds, four serial arms, 2,048 paired trials per run, and a valid 4K prior.

| 16K evidence | Actual result |
|---|---|
| Valid C1B metadata | `GATE2_CONFIRMED_PASS` |
| One row missing both warmup flags and reader hash | `GATE2_CONFIRMED_PASS` |
| One missing reader hash with explicit positive flags | `GATE2_CONFIRMED_PASS` |
| Explicit `calibrate_local=False` | `HOLD_INVALID_CONTENTION` |

The missing-evidence cases incorrectly report `contention_valid=True`.

**Required fix:** Require affirmative C1B evidence for trial-backed contention confirmation, resolving metadata from trusted ledger arguments or individual runs. Reject absent evidence and preserve the frozen historical rate-only tests separately.

### P0-2 — Direct Gate 2 bypasses collateral and Fréchet validation

[phase2_experiment.py:985–987](remapkv/phase2_experiment.py#L985), [1040–1069](remapkv/phase2_experiment.py#L1040)

`gate2()` calls `_validate_primary(run, eval_pairs)` with `check_marginals=False`. The newly strengthened validation therefore remains inactive during direct confirmation.

I reproduced the original P0-A counterexample using `standard_revision`, including explicit ledger arguments and a valid 4K prior. Only one 16K A4 row was changed.

| Evidence | Mean collateral degradation | Actual verdict |
|---|---:|---|
| Control 1.0, revision 0.875, reported degradation 0 pp | 0 pp | `GATE2_CONFIRMED_PASS` |
| Same observations, corrected degradation 12.5 pp | 2.5 pp | `GATE2_CONFIRMED_STOP` |

Direct confirmation also accepted missing collateral marginals and an impossible paired probability below the Fréchet lower bound.

**Required fix:** Apply strict marginal validation to trial-backed confirmation candidates before calculating either route. Retain an explicitly limited compatibility path for historical descriptive fixtures.

Both P0 findings concern direct `gate2()` usage. `_validate_shard()`, `merge_shards()` and `load_prior()` correctly rejected these malformed ledgers in the independently exercised paths.

## 2. P1 finding

### P1-1 — Strict plateau thresholds admit exact-boundary changes

[phase2_experiment.py:405–418](remapkv/phase2_experiment.py#L405)

Floating-point subtraction can round an exact boundary below its threshold.

With `--dev-pairs 100`, constant route CE and three checkpoints:

| Correct pairs | Computed movement | Incorrect result |
|---|---:|---|
| 40 → 41 → 41 | 0.9999999999999953 pp | `strict_1pp_passed=True` |
| 40 → 42 → 42 | 1.9999999999999962 pp | `passed=True` |

The existing boundary regression uses a zero baseline and misses these cases.

**Required fix:** Compare integer changes in paired successes against the panel size, or use an equivalent exact threshold comparison.

The planned 1,024-pair pilot is unaffected by these exact accuracy boundaries.

## 3. Checklist results

| Check | Result | Evidence |
|---|---|---|
| Frozen MEIS v1 directories | PASS | Zero tracked or untracked changes in frozen directories |
| Frozen benchmark | PASS | Exact required SHA-256 |
| Three frozen test files | PASS | Byte-identical to `HEAD` |
| Triton kernel math | PASS | All 14 JIT functions byte-identical, 40/40 `tl.dot` calls retain `allow_tf32=False` |
| `decode_step`, `profile_decode` | PASS | Both function bodies byte-identical |
| Fixed disjoint development panel | PASS | `base + 15_000_000`, preserved across interruptions |
| Plateau screening | PARTIAL | Both intervals and CE guards correct, P1-1 remains |
| Initialization hash and nuisance mass | PASS | Full initial state hashed, same-pass write measurements, A0 returns `None` |
| Production paired outcomes | PASS | Original `"0123..."` encoding retained across all six arms |
| Backend telemetry | PASS | Family counters, failed specialization keys and restart rejection verified |
| Absolute local floor and explicit η guard | PASS | Chance-level, sub-90%, η=0 and missing control-world evidence rejected |
| C1B confirmation provenance | FAIL | P0-1 |
| Strict marginal validation | PARTIAL | Strict validator and merger pass, direct confirmation has P0-2 |
| Six-arm C1B transfer | PASS | A0, A1, A2, A3, A4, A7 verified |
| Mechanistic diagnostic exclusion | PASS | CLI and confirmation checks reject both diagnostic controls |
| Trained-checkpoint Triton parity | PASS | All four serial arms passed on CUDA |
| Pilot and ablation manifests | PASS | All 60 specifications accepted by scheduler construction |

Verified benchmark digest:

```text
c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98
```

## 4. Mechanistic controls

- **Local LR decoupling:** All B1–B4 combinations assign `reader.local.*` and `local_head.*` independently of the warmed reader multiplier.
- **A3 isolation:** Local Q/K/V use \(N(F(x))\). Remote queries, archive construction and residual processing preserve the original recurrent pathway. Perturbing the recurrent displacement leaves isolated local outputs bitwise invariant.
- **Centered VA:** Uses the detached mean of observed pre-FFN query inputs and computes \(F_Q(x+\delta)-F_Q(x)\), preserving lexical labels and negative candidates.
- **Default numerical behavior:** Independent comparisons against `HEAD` across all six arms, hard and soft routing, found bitwise-identical original output fields, losses, effective learning rates and parameter gradients.

One compatibility qualification remains. [phase2_models.py:625](remapkv/phase2_models.py#L625) extends `Phase2Output` from nine to ten fields, and [lines 847–848](remapkv/phase2_models.py#L847) gather detached query context even when centered VA is disabled. Default numerical behavior is preserved, although the output interface and execution overhead have changed.

## 5. Manifest and scheduler readiness

I generated the manifests in memory and exercised the installed scheduler's JSONL loader, node inventory, duplicate identity checks and bulk task constructor.

| Manifest | Jobs | Result |
|---|---:|---|
| Six-arm, two-regime pilot | 36 | PASS |
| B1 — C1, local LR 1.0 | 6 | PASS |
| B2 — C1, local LR 0.15 | 6 | PASS |
| B3 — C1B, local LR 1.0 | 6 | PASS |
| B4 — C1B, local LR 0.15 | 6 | PASS |
| **Total** | **60** | **PASS** |

All 60 checkpoint directories, result directories, local result destinations and signatures are individually unique.

The pilot correctly specifies seeds 11, 12 and 13, 4,096 tokens, 3,000 steps, batch size 4, 2,048 primary pairs, 1,024 development pairs, 256 stress pairs and all seven requested development checkpoints.

## 6. Independent verification

CUDA verification used an RTX 4060 Laptop GPU, PyTorch `2.8.0+cu128` and Triton `3.4.0`.

| Verification | Result |
|---|---:|
| Read-only pytest cases, including all 249 frozen tests | 318 passed |
| Memory-backed checkpoint, shard and manifest pytest cases | 68 passed |
| Trained CUDA parity — A2/A3/A4/A7 | 4 passed |
| CUDA fallback persistence and restart rejection | 1 passed |
| **Total independently exercised** | **391 passed** |

The trained parity checks used 20 optimization steps at length 512, a real joint C1B initialization, fresh evaluation inputs, forward outputs, write gates, selected pages and all parameter gradients.

To honor read-only mode, checkpoint and ledger tests used in-memory storage. Physical atomic replacement and file locking were not exercised. Six launcher environment-probe tests requiring temporary executable files were excluded. This is therefore not an independent reproduction of the complete unmodified 397-test invocation.

**Recommendation:** The 36-job pilot and 24-job ablation manifests are structurally ready. Block formal confirmation until both direct Gate 2 failures are closed with regression tests. Correct the plateau boundary comparison before relying on configurable panel sizes.

P0_COUNT: 2
P1_COUNT: 1
VERDICT: FAIL