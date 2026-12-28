# Independent Tier-L Forensic Audit — Turn-11 Stage A

**Verdict — FAIL. Hold the Stage B Canary until the R2 shortcut is corrected.**

The implementation passes all 99 requested tests. The corrected GDN recurrence, genuine donor redirects, conditional rebinding, and causal state snapshots are substantially sound. However, an independently reproduced benchmark shortcut invalidates the intended mechanistic interpretation of R2.

I also identified seven important issues involving numerical tolerances, experimental isolation, and protocol compliance.

The audit was read-only. No repository files were modified.

## 1. P0 — Blocker

### P0-01 — R2 admits a deterministic shortcut that ignores directive entity identity and polarity

**Location:** `nope_router_runner.py:294,307–311,341–343`

The crossed generator constructs each updated project's alternatives as follows.

```python
active = (3 * i + 1, 3 * i + 2)
rejected = (3 * i, 3 * i)
```

The rejected vault is **always the project's initial vault**.

Consequently, an algorithm can solve the entire challenge by:

1. Extracting the initial project-to-vault bindings.
2. Reading each directive as an unordered pair of vault names.
3. Identifying the project through the vault that appeared in the initial bindings.
4. Assigning the other vault to that project.
5. Preserving the remaining project's original binding.

This algorithm ignores every directive's project name, positive verb, negative verb, and clause order.

**Independent reproduction**

I executed this shortcut against the actual generator using the [official Qwen2.5-1.5B-Instruct tokenizer](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/tokenizer.json), development seed 81, and indices 0–63.

| Length | Quartets | Correct page predictions | Accuracy |
|---|---:|---:|---:|
| 4K | 64 | 768/768 | **100%** |
| 16K | 64 | 768/768 | **100%** |

The query-blind control cannot detect this shortcut because the algorithm still uses the queried entity to retrieve its reconstructed binding.

This compromises the independent-update requirement in `26_web_turn11_diagnosis.md:419–438`.

**Required correction:** Use both non-initial alternatives as the approved and rejected candidates, exchanging their roles between counterfactual worlds.

```python
active = (3 * i + 1, 3 * i + 2)
rejected = (3 * i + 2, 3 * i + 1)
```

Add an adversarial regression test demonstrating that removing directive entity names and polarity information makes the assignment ambiguous.

---

## 2. P1 — Important findings

| ID | Finding | Evidence and required correction |
|---|---|---|
| P1-01 | FP32 GDN parity exceeds contractual tolerances on correlated inputs | `nope_router.py:41,60–70`. Repeated unit keys produce excessive Gram and decay-gradient discrepancies. Add a correlated-key regression and resolve the precision contract. |
| P1-02 | Prediction exchange can pass vacuously | `nope_router_runner.py:653–665`. Identical natural predictions satisfy exchange even when swapping does nothing. Report the number of informative pairs and exchange conditional on differing predictions. |
| P1-03 | Common-future isolation is page-granular | `nope_router_runner.py:899–915`. Post-directive filler within each directive page remains world-dependent. Enforce token-level isolation if required by `27:129`, or explicitly register page-level isolation. |
| P1-04 | Unrelated preservation is pooled across worlds | `nope_router_runner.py:609–611,658–661`. Stage B requires ≥70% in **each** world. An example with 100% control and 40% revision would report 70% pooled. Export separate control/revision preservation metrics. |
| P1-05 | Missing presentation-order hash | `nope_router_runner.py:617–650,1045–1067`. Seeds and usage counts are recorded, but the actual ordered training-index stream is never hashed. This violates `26:654`. |
| P1-06 | Incomplete training and validation accounting | `nope_router_runner.py:602–611,638–650,1135–1136`. Validation CE and per-arm training cost are absent despite `26:588,744`. Only aggregate wall time is recorded. |
| P1-07 | Evaluation panels cannot all reuse the same trained checkpoints | `nope_router_runner.py:403–406,495,567,936–940,1103–1107`. Legacy mode changes training and copy calibration. The 16K transfer option omits crossed evaluation. Separate training protocol from reporting protocol and support crossed transfer with fixed weights. |

### P1-01 — Numerical counterexample

I reproduced this discrepancy independently on both CPU and CUDA.

Test configuration:

- \(D=C=64\)
- \(k_t=v_t=e_0\)
- \(M_0=0,\ G_0=64e_0e_0^\top\)
- \(\alpha_t=0.9,\ d_t=\sigma(9.5)\)
- Frobenius radius 16
- Scalar loss \(M_{00}+G_{00}\)

| Maximum absolute error | CPU FP32 | CUDA FP32 | Required |
|---|---:|---:|---:|
| \(M\) | 1.19e-7 | 2.38e-7 | <1e-5 |
| \(G\) | **9.92e-5** | **9.92e-5** | <1e-5 |
| Decay gradient | **1.07e-4** | **1.07e-4** | <1e-4 |

FP64 discrepancies remained below \(4.0\times10^{-13}\).

This is an accumulation-order precision issue. The recurrence is algebraically correct, and A2 does not consume its Gram matrix for scoring. I therefore classify it as P1.

### P1-02 — Exchange assertion qualification

The following inputs pass the current assertion.

```python
natural = [5, 5]
swapped = [5, 5]
gold = [5, 7]
```

Observed results:

| Metric | Value |
|---|---:|
| `pred_exchange_rate` | 1.0 |
| `pred_flips` | 0.0 |
| `genuine_donor_redirect` | 0.0 |

A no-op swap with distinct natural predictions correctly raises an assertion.

The exchange calculation satisfies its literal definition. Its interpretation as independent evidence of successful intervention requires informative pairs. Preserve the existing unconditional metric and additionally report informative coverage.

### P1-03 — Exact isolation boundary

In the full-width, 28-layer BF16 CUDA compatibility probe, both R2 directives ended at page offset 15.

| Length | World-dependent filler rows after each directive | Differences outside directive pages |
|---|---:|---:|
| 4K | 49/49 | 0 |
| 16K | 49/49 | 0 |

The existing tests at `test_nope_router.py:395–426` explicitly exclude entire directive pages from their equality comparisons.

This does not invalidate the router's causal state-cut implementation. It limits the stronger claim of bitwise-identical hidden states immediately after the directive text.

---

## 3. Mandatory verification checklist

### 3.1 Frozen file integrity — PASS

Verified HEAD `fc57b7c7dfd2705830eab300b08feba0c00e9492`.

The exact requested `git diff HEAD -- ...` command returned empty output before and after the audit.

Every working-tree SHA-256 matched its corresponding HEAD blob.

| Frozen file | Verified SHA-256 |
|---|---|
| `core.py` | `11373479b67647baf5dd66e9df61fb89da8685125703c4def9e31afe3605ae76` |
| `phase2_benchmark.py` | `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98` |
| `rope_adapter.py` | `a806360fac1b2e386d20c93296e8a0383fc29210950eff8ec9a44d87c3a70215` |
| `stage0a_benchmark.py` | `c2ac3348fbaa227cf96cbc0c90f7dd5aa570af3969a4404589d0f08d45658c18` |
| `stage0a_runner.py` | `56e7a96fce7ac452b26a1acb6b677aad6ac1649b5eabf0d0d6e3bcc24a5704f6` |

The three audited files remain untracked. The wider repository already contained a modified `workflow/ROADMAP.md` and unrelated untracked artifacts.

### 3.2 Exact token-decay GDN — Algebraic PASS

`nope_router.py:27–71` correctly implements the exclusive suffix-product identity.

\[
D=\prod_{j=1}^{C}d_j,\qquad
s_i=\prod_{j=i+1}^{C}d_j
\]

The WY solver receives \(DM_0\) and \(s_iv_i\). The Gram update independently computes

\[
G_C=DG_0+\sum_i\alpha_i s_i k_i k_i^\top.
\]

The deliberate `rho=0.0` is correct. It bypasses the zero-gate derivative suppression in `core.py:258–261`, while discarding the WY kernel's Gram output.

Independent randomized CPU probes at \(D=C=64\), including zero gates, near-zero decays, multiple chunks and active Frobenius projection, produced:

| Precision | Maximum forward error | Maximum gradient error |
|---|---:|---:|
| FP64 | 8.88e-16 | 2.61e-15 |
| FP32 | 4.77e-7 | 2.86e-6 |

The correlated-input exception is documented under P1-01.

**A2 fairness:** No unfair initialization, gradient-flow, decay-clamping, or parameter-budget handicap was established.

| Arm | Shared parameters | Total parameters |
|---|---:|---:|
| `c0_static` | 607,810 | 607,810 |
| `query_blind` | 607,810 | 607,874 |
| `slot_memory` | 607,810 | 608,834 |
| `a2_gdn` | 607,810 | 656,995 |
| `a4_wy` | 607,810 | 607,810 |
| `a4_innov` | 607,810 | 607,813 |
| `a3_residual` | 607,810 | 706,114 |

All seven shared initializations matched bitwise. A2 decay-network and decay-bias gradients were nonzero.

### 3.3 Donor redirects, joint-4 and archiving — PASS with exchange qualification

Verified `nope_router_runner.py:653–665,699–803`.

- Both routing and generation require `swapped != natural` **and** `swapped == other_gold`.
- Swapped routing recomputes scores from `final.flip(0)`.
- Swapped generation uses a distinct decoder-cache intervention key.
- `joint4` requires correctness of all four answers.
- Static genuine redirects are explicitly rejected.
- Zero-state predictions remained identical across worlds in the independent probes.
- JSONL preserves natural, zero, swapped, unrelated and rebound predictions, raw generation token IDs, gold labels, cut margins, and prefix fingerprints.

The zero-state path has no dedicated genuine-redirect assertion. Its current construction prevents redirects under deterministic decoding.

### 3.4 Four-cut diagnostics — PASS

Verified `nope_router.py:202–239` and `nope_router_runner.py:699–732`.

Partial chunks are evaluated independently for snapshots. The continuing scan replays the original complete chunk, preserving its projection schedule and pre-chunk innovation statistics.

| Snapshot | Actual boundary |
|---|---|
| \(M_I\) | `initial_span[1]` |
| \(M_B\) | `directive_start` |
| \(M_D\) | `directive_end` |
| \(M_F\) | Full writer length |

Independent mutation probes found bitwise-identical snapshots after modifying tokens at or beyond each cut. Final snapshots matched ordinary `build_state`.

The unrelated margin correctly excludes its gold page from the competing maximum. Mean, median, q10, negative rate and top-1 accuracy are computed correctly.

### 3.5 R1 and R2 benchmark invariants

I verified benchmark construction using the official Qwen tokenizer at both production lengths.

| Invariant | Result |
|---|---|
| R1 split-disjoint vocabulary and token IDs | PASS |
| R1 training pools | 120 projects, 190 vaults, 10 containers, 12 verb pairs |
| R1 template families | 8 train, 2 dev, 2 test |
| R1 identical binding phrasing | PASS |
| R1 randomized order balanced within each 32-example block | PASS |
| R1 redaction and neutral-host identity | PASS |
| R2 three distinct projects and nine distinct record pages | PASS |
| R2 independent factorial interventions and unchanged P2 | PASS |
| R2 both directive pages neutralized and excluded | PASS |
| R2 payload redaction | PASS |
| R2 hidden isolation immediately after directive text | P1-03 |
| R2 independent entity-binding challenge | **P0-01** |
| `query_blind` ignores query contents, including NaN inputs | PASS |

### 3.6 Conditional rebinding and training accounting

Verified `nope_router_runner.py:384–392,592–598,668–686,709–753,1045–1073`.

Both generation endpoints correctly compute

\[
R_{\mathrm{retain}}
=\frac{\sum_i T_i^{\mathrm{orig}}T_i^{\mathrm{fresh}}}
{\sum_iT_i^{\mathrm{orig}}}.
\]

An independent four-example counterexample distinguished conditional retention from marginal ratios.

| Intervention | Marginal fresh/original ratio | Actual reported retention |
|---|---:|---:|
| Fixed page | 150% | **50%** |
| Rerouted | 100% | **100%** |

Zero original successes correctly produce JSON `null`.

Additional checks passed:

- Sparsity is applied once per world.
- The 800-entry, 4,000-draw training stream visited every entry exactly five times.
- Cache, validation, training order, copy reader, evaluation, crossed evaluation and rebinding use separate seed namespaces.
- Prefix SHA-256 is checked before and after evaluation, including original and rebound hosts.
- The shared copy-reader fingerprint is rechecked after evaluation.

---

## 4. BF16 / CUDA / Qwen compatibility

**No reproducible shape, dtype, checkpointing, or CUDA crash was found.**

The pretrained checkpoint was unavailable at its configured local path. I therefore performed two independent CUDA compatibility probes using randomly initialized weights, including a full 28-layer model matching the production architecture.

The full-size probe used 1,543,714,304 parameters, BF16, SDPA, hidden width 1536, 12 attention heads, two KV heads, layer 12, and the official tokenizer.

Hardware was an NVIDIA GeForce RTX 4060 Laptop GPU with 8 GiB VRAM, running PyTorch 2.8.0+cu128.

| Check | 4K | 16K |
|---|---|---|
| Remote page count | 56 | 248 |
| BF16 writer and archive extraction | PASS | PASS |
| A3 residual scoring | PASS | PASS |
| Slot-memory state shape | `[4,16,64]` | `[4,16,64]` |
| Crossed score shape | `[4,56]` | `[4,248]` |
| Original and neutral oracle prompts | PASS | PASS |
| Single-page decode checks | PASS | PASS |
| KV immutability | PASS | PASS |
| Peak allocated VRAM across full-size probes | 3,499 MiB | 5,095 MiB |

The full-size 4K copy-reader backward step also passed, using exactly 688,128 trainable parameters. The reduced-depth CUDA probe exercised all seven arms through training and evaluation.

**Resource qualification:** The default 800-pair training cache plus 16 validation pairs requires at least 18.08 GiB of host RAM at 4K before question tensors and allocation overhead. Direct 16K training would require approximately 75.45 GiB. The separate 16K transfer evaluation streams examples.

These probes establish substantial compatibility evidence. Pretrained-model numerical behavior, convergence, and sustained live memory usage remain unverified.

---

## 5. Test execution

The requested suite completed with CPU and CUDA parametrizations enabled.

```text
$ pytest -q remapkv/tests/test_nope_router.py
........................................................................ [ 72%]
...........................                                              [100%]
99 passed in 7.92s
```

The companion frozen-math regression suite also passed.

```text
$ pytest -q remapkv/tests/test_gate0_math.py
........................                                                 [100%]
24 passed in 2.13s
```

Bytecode and pytest cache writes were disabled.

## 6. Stage B recommendation

**Do not launch the registered Stage B Canary with the current R2 generator.** Correct the deterministic shortcut and add its regression test first.

Resolve the P1 findings affecting the Stage A correctness lock and preservation gate before committing the full training budget. Also ensure the eventual launch explicitly requests `--eval-pairs 128 --crossed-eval`, since the live defaults select 64 evaluation pairs and omit crossed evaluation.

No P2 findings warrant reporting.

| Audit summary | Result |
|---|---:|
| **Verdict** | **FAIL** |
| **P0** | **1** |
| **P1** | **7** |
| **P2** | **0** |