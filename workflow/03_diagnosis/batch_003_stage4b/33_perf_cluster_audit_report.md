# Tier-L forensic audit

**6 P0 findings · 7 P1 findings · 1 P2 finding**

The editable scan has reproducible gradient-equivalence failures. The shard merger can also issue `GATE2_CONFIRMED_PASS` from inconsistent evidence.

All seven requested files were inspected against `HEAD` (`66dc685`). No files were modified.

## 1. Frozen and anti-drift guard

| Check | Result |
|---|---|
| Frozen MEIS v1 code and paper directories | PASS — zero changes |
| `remapkv/phase2_benchmark.py` | PASS — zero changes |
| `remapkv/tests/test_gate0_math.py` | PASS — identical Git blob |
| `remapkv/tests/test_benchmark_phase1.py` | PASS — identical Git blob |
| `remapkv/tests/test_phase2.py` | PASS — identical Git blob |

Verified benchmark SHA-256 against both the working tree and `HEAD`.

```text
c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98
```

There is an additional tracked modification to `workflow/ROADMAP.md:47` outside the requested implementation scope, plus untracked experiment and workflow artifacts. None affect the frozen directories.

## 2. P0 — Correctness blockers

### P0-1. Incorrect Frobenius projection backward at exactly radius 16

**Locations:** `remapkv/triton_scans.py:194–199,240–245`, `remapkv/phase2_models.py:155–158`, `remapkv/core.py:217–222`.

The fused backward applies the radial-gradient correction only when `scale < 1`. PyTorch's `clamp_max(1)` passes the gradient at equality.

I reproduced this with `D=16`, `C=4`, initial `M=diag(15,5,2,1,1,0,…)`, unit fifth-coordinate keys and values, and open gates. The write residual is zero and the Frobenius norm is exactly 16.

| Quantity | Triton interpreter | PyTorch |
|---|---:|---:|
| Forward `M[0,0]` | 15 | 15 |
| Radial-loss gradient `dM[0,0]` | **15** | **0** |

There is also a forward discrepancy for inactive chunks with an incoming matrix outside the ball. The fused kernel preserves `M[0,0]=32` bitwise, while the reference projects it to 16. The existing reference explicitly requires projection on inactive writes in `remapkv/tests/test_gate0_math.py:206–215`.

The implementation needs a consistent projection contract and an equality-aware backward.

### P0-2. Missing upper-bound derivative of Gram support

**Locations:** `remapkv/triton_scans.py:127–130,276–282`, `remapkv/phase2_models.py:184–189`, `remapkv/core.py:148–150`.

The fused derivative uses:

```python
(raw >= 0.) & (raw < norm_sq)
```

At the upper bound, it discards the derivative through `norm_sq`. PyTorch's `minimum(norm_sq)` propagates the upper-bound derivative and splits ties.

With valid PSD `G0=10⁹ I`, a unit basis key and an admission network using only support, FP32 rounds raw support to exactly one.

| Quantity | Triton interpreter | PyTorch |
|---|---:|---:|
| Admission logit | 1.7310586 | 1.7310586 |
| Key-coordinate gradient | **0** | **1.8553411** |

This is an extreme initial Gram, but the public scan accepts it. Exact gradient equivalence fails.

### P0-3. Innovation clamp backward differs at an FP32 rounding boundary

**Locations:** `remapkv/triton_scans.py:131–136,280–287`, `remapkv/core.py:170–174`.

The fused backward tests `abs(cos) <= 1`. The reference differentiates the rounded expression `0.5 * (1 - cosine)` through its clamp.

For `cos=-1.0000001192092896`, that expression rounds to exactly `1.0`. PyTorch passes its boundary gradient. Triton suppresses it.

Reproduced using prediction `(1e-6, 5e-7, 0, …)` and normalized target `(-0.89429009, -0.44748789, 0, …)`.

| Matrix gradient | Triton interpreter | PyTorch |
|---|---:|---:|
| First component | **0** | −56.90625 |
| Second component | **0** | 113.78125 |

The `1e-6` validity guard itself is correct. The discrepancy occurs in the subsequent clamp derivative.

### P0-4. Shard merger can confirm drastically insufficient or contradictory evaluation evidence

**Locations:** `remapkv/phase2_experiment.py:527–540,746–788,885–895,911–915,1700–1715`.

`_validate_shard()` checks declared `eval_pairs`, training-history length and data seeds. It does not reconcile those declarations with actual primary counts, encoded outcomes or reported accuracy.

I reproduced both false confirmations using the actual merger and `gate2()` with in-memory shard JSONs.

| Evidence supplied across five seeds and both lengths | Returned status |
|---|---|
| 2,048 declared pairs, only **one actual pair per seed** | `GATE2_CONFIRMED_PASS` |
| A4 reported perfect accuracy while its encoded paired outcomes showed **zero successful copies** | `GATE2_CONFIRMED_PASS` |

The first case contained only five common-hit pairs across all seeds.

The new fixture at `remapkv/tests/test_triton_and_sharding.py:335–368` omits the underlying counts and outcomes, allowing this validation gap to survive.

### P0-5. `--prior-4k` accepts incompatible or incomplete confirmation ledgers

**Locations:** `remapkv/phase2_experiment.py:1654–1683,1732–1742,1767–1775,1900–1903`.

Architecture, optimizer, dtype and conventions are compared within a length. `load_prior()` omits these comparisons across lengths and also omits per-seed Torch-version matching.

Additionally, absence of `complete` bypasses `_validate_shard()` entirely. Current monolithic runs still write intermediate ledgers without this marker.

Both cases reproduced `GATE2_CONFIRMED_PASS`:

- A 4K SGD/FP16/width-32 ledger paired with 16K AdamW/FP32/width-128 evidence.
- An unmarked 4K ledger declaring six seeds but containing only five completed seeds, paired with those five 16K seeds.

The heterogeneous GPU mapping itself works correctly. Changing one seed's GPU model between lengths was rejected.

### P0-6. Joint-reader verification accepts contradictory C1B transfer evidence

**Locations:** `remapkv/phase2_experiment.py:1112–1118,1207–1210,1226–1239,1258–1260,1630–1641`.

The original C1B pass criterion requires every transfer arm to achieve at least 99.5% remote copying. `_valid_reader_check()` trusts the stored `passed` flag without independently verifying those transfer results or their reader hashes.

I reproduced `GATE2_CONFIRMED_PASS` with every transfer arm reporting zero remote-copy accuracy and mismatching transfer hashes alongside `passed=True`.

The joint cache fixture at `remapkv/tests/test_triton_and_sharding.py:241–259` even accepts a report missing transfer evidence entirely.

The tensor SHA-256 verification works. The scientific evidence verification is incomplete.

## 3. P1 — Reliability and portability

| ID | Location | Finding |
|---|---|---|
| P1-1 | `remapkv/triton_scans.py:545–552` | GDN decay-gradient cancellation is amplified by division by small decay. With zero initial state, `q=k=v=e₁`, `β=.9` and first decay `1e-6`, the mathematically zero first decay gradient became `0.0596046` in Triton interpretation and `0.0149012` in PyTorch FP32. |
| P1-2 | `remapkv/triton_scans.py:244,685–689` | The public API accepts `max_frob_norm=0`. Active projection backward divides by zero. I reproduced nonfinite matrix and bias gradients. |
| P1-3 | `remapkv/phase2_experiment.py:229–249,1792–1810` | Checkpoint identity records device type but omits GPU model, Torch/Triton versions and effective scan backend. A mid-arm restart can silently change numerical execution while satisfying checkpoint identity. |
| P1-4 | `remapkv/phase2_experiment.py:1614–1620,1758–1769` | Merge completeness is inferred from the observed Cartesian product. A single A2 confirmation shard produced `complete=True` with `HOLD`. Four complete seeds also produced `complete=True` despite the five-seed confirmation requirement. Missing entire seed or arm groups can escape detection. |
| P1-5 | `remapkv/phase2_experiment.py:392–394`, `remapkv/tests/test_triton_and_sharding.py:303` | The emitted `SCHEDULEURM_PROGRESS: 50/2000 ...` format is unrecognized by the installed scheduler. Both progress parsers returned `None`. The scheduler expects structured JSON after `SCHEDULEURM_PROGRESS ` at `../scheduleurm/skill/eta_tracker.py:2253–2258,2404–2417`. |
| P1-6 | `remapkv/scripts/build_pilot_manifest.py:87–100`, `remapkv/phase2_experiment.py:42–51` | Distinct local-loss weights `1.0` and `1.000001` produce identical checkpoint and result paths through `:g` formatting. Custom in-package reader caches outside `runs/` also leave random `.tmp` files exposed to concurrent scheduler `rsync --delete` staging. |
| P1-7 | `remapkv/scripts/cluster_env.sh:14–27`, `remapkv/phase2_models.py:679–682`, `remapkv/scripts/bench_triton_speedup.py:118` | Interpreter selection checks CUDA availability and Python version only. An earlier environment missing required `nn.RMSNorm`, or Triton for the benchmark, prevents selection of a later compatible environment. |

## 4. P2 — Test precision

**P2-1.** `remapkv/tests/test_triton_and_sharding.py:81–96` checks signed-zero preservation through integer reinterpretation for `M`, but uses ordinary `torch.equal` for `G`. Positive and negative floating-point zero compare equal. The test does not establish the requested bitwise invariant for both matrices.

## 5. Verified mathematical and operational invariants

| Check | Result |
|---|---|
| Editable inactive fused write | PASS — skips both state updates, preserving bits |
| Nonzero initial `G0` and dirty-factor refresh | PASS — `triton_scans.py:152–153,170–172,187–193` |
| Cholesky and inverse construction | PASS — `triton_scans.py:111–124` |
| WY lower-triangular forward and upper-transpose backward | PASS — `triton_scans.py:94–108,247–261,527–541` |
| Deadzone closed-gate subgradient at `p == tau` | PASS — reproduced zero write and zero bias gradient |
| Innovation epsilon guard | PASS — clamp exception documented in P0-3 |
| GDN forward and reverse equations | PASS algebraically, subject to P1-1 |
| Slot recurrence, attention and reverse adjoint | PASS — `triton_scans.py:305–409` |
| IEEE FP32 dot configuration | PASS — **40/40** `tl.dot` calls explicitly specify `allow_tf32=False` |
| Wrapper host-device synchronization | No explicit tensor-to-host synchronization found |
| Donor swaps | PASS in interpreter comparisons, including null pairs |
| Single-token decode fairness | PASS by dispatch inspection and interpreter checks |
| Eval cache isolation | PASS — all 28 tested regime, seed and option combinations |
| CPU checkpoint restoration | PASS — exact model, optimizer, scheduler, history, step, initial metrics and Torch RNG |
| Reader tensor hash and writer serialization | PASS by inspection and memory-backed contention test |
| Duplicate, explicitly incomplete and inconsistent per-seed placement rejection | PASS |
| Heterogeneous GPU models across seeds | PASS with consistent per-seed placement across lengths |

The decode path remains reference-only at `remapkv/phase2_models.py:354–360`. `profile_decode()` excludes prefill and warmup from timed decoding at `remapkv/phase2_experiment.py:717–729`. I found no selective Triton latency advantage in the measured loop.

### Scheduler manifest

I exercised the installed scheduler's actual bulk JSONL parser and task builder in memory.

| Manifest | Accepted jobs |
|---|---:|
| Default 4K pilot | 30/30 |
| Default 4K confirmation | 50/50 |
| Default 16K confirmation | 50/50 |

All requested fields were accepted and correctly propagated, including `cwd`, `cmd`, `ckpt_dir`, `ckpt_glob`, `resume_flag`, `result_dir`, `local_result_dir`, `stage_excludes`, `vram` and `progress_total`.

All 130 default checkpoint and result destinations were unique. The launcher is executable and passes `bash -n`. No jobs were submitted.

## 6. Verification coverage and limitations

| Verification | Result |
|---|---:|
| CPU pytest cases without temporary-file fixtures | 224 passed |
| Additional pytest cases using memory-backed file operations | 12 passed |
| CUDA-dependent pytest cases | 56 skipped |
| CPU-adapted Triton interpreter parity cases | 21 passed |

The ordinary interpreter cases covered all five recurrent arms at the three tested dimension/chunk combinations, sparse editable writes, and donor swaps. The additional targeted counterexamples exposed the P0 failures above.

CUDA was unavailable in this environment. Consequently, actual GPU compilation, CUDA Graph capture and replay, CUDA checkpoint reproducibility, hardware latency and peak VRAM remain unverified. Filesystem publication was inspected statically, with concurrency exercised through memory-backed storage and real POSIX locking.

**Recommendation:** Block formal confirmation until the editable adjoints and ledger-evidence validation are corrected and covered by regression tests.

VERDICT: FAIL