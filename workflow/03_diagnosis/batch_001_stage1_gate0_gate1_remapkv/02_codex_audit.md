# Tier-L Forensic Audit — Batch 001

## Verdict — **FAIL**

**Hold Phase II.** The mathematical implementation is substantially faithful, and the recorded Gate 1 results are internally consistent. However, the untrained model already passes every implemented Gate 1 criterion across all three seeds. The experiment therefore fails to establish learned address revision.

I also identified a literal Gate 0 bitwise no-op violation and independently reproduced a numerical divergence in the Mode S optimization.

| Audit dimension | Verdict |
|---|---|
| Core mathematical formulas | PASS |
| Supplied test suite | PASS — 46/46 |
| Strict Gate 0 contract | FAIL — mixed-batch no-op |
| Payload isolation | PASS |
| Direct gold-page input isolation | PASS, with representation caveat |
| Admission-label isolation | FAIL |
| Learned Gate 1 demonstration | FAIL |
| Ledger arithmetic | PASS |
| Rank-1 negative control | CONDITIONAL_PASS |
| HOLD restrictions and frozen v1 integrity | PASS |

All inspection and experiments were performed read-only. No files were modified.

---

## 1. P0 — Gate 1 is already solved at initialization

### Independent step-zero reproduction

I instantiated the original, unmodified `ReMapKV` initialization and evaluated it **before any optimizer step**, using the recorded seeds, all 6,144 primary pairs, all 6,144 Mode S offset-grid pairs, and both global-rule controls.

| Metric | Step 0, CPU | Trained CUDA ledger | Locked requirement |
|---|---:|---:|---:|
| Oracle accuracy | 100% | 100% | ≥99% |
| Blind accuracy | 1.0417% | 1.0417% | ≤2% |
| Revised target accuracy | **100%** | 100% | ≥95% |
| Stale-page rate | 0% | 0% | ≤5% |
| Paired both correct | **100%** | 100% | ≥90% |
| Unrelated degradation | 0 pp | 0 pp | ≤2 pp |
| Correction interchange | **100%** | 100% | ≥90% |
| State interchange | 100% | 100% | Diagnostic |
| Offset range | 0 pp | 0 pp | ≤5 pp |
| Compatible joint success | 100% | 100% | Positive control |
| Incompatible joint success | 0% | 0% | Negative control |
| Distractor zero fraction | 100% | 100% | Diagnostic |
| `D_target` | 0.102006 | 10.239127 | Diagnostic |
| `D_collateral` | 2.84 × 10⁻¹⁵ | 3.45 × 10⁻⁶ | Near zero |
| `overwrite_margin` | 0.145751 | 0.921024 | Diagnostic |
| **`gate1_pass.all`** | **TRUE, 3/3 seeds** | **TRUE, 3/3 seeds** | Required |

References — `phase1_experiment.py:558–600`, `gate1_S_full.json:106–135,1227–1256,2348–2377,3417–3548`, locked plan `:193–198`.

### P0-01 — Prealigned address geometry

**Evidence**

- `benchmark.py:107–111,213–235` constructs orthonormal binding factors and uses archive addresses directly as object representations.
- `phase1_experiment.py:90–98` initializes \(W_a=[I,I]/\sqrt2\), \(W_b=I\), \(P_Q=I\), and \(\gamma=12\sqrt d\).
- `benchmark.py:264–268` gives ordinary queries a comparatively weak random component.

These choices supply an effective associative lookup mechanism before training.

The initialization also explains why overwrite succeeds despite mean fork admission being only approximately 0.173. For equal initial and revision gates \(\alpha\), an isolated binding transitions as

\[
M_1k=\alpha v_{\rm old},
\qquad
M_2k=\alpha v_{\rm new}+\alpha(1-\alpha)v_{\rm old}.
\]

Consequently,

\[
(v_{\rm new}-v_{\rm old})^\top M_2k
=\alpha^2(1-v_{\rm old}^\top v_{\rm new})>0.
\]

The plan's \(\alpha>0.5\) overwrite corollary assumes the previous binding is already at unit strength. That assumption does not hold here.

**Independent initialization ablations**, evaluated over the same 6,144 primary pairs:

| Untrained configuration | Revised target accuracy |
|---|---:|
| Stock initialization | 100% |
| Only `gamma` changed to 1 | 24.01% |
| Only `P_Q` randomized orthogonally | 0.83% |
| No correction | 1.04% |

The initialization is causally decisive.

### P0-02 — Admission supervision is recoverable exactly from input features

**Evidence** — `benchmark.py:28–34,276–295,325–339`, `phase1_experiment.py:39–56`.

| Context | `statement` | `qualified` | Event label |
|---|---:|---:|---:|
| Background | 0 | 0 | 0 |
| Assertion | 1 | 0 | 1 |
| Quoted | 1 | 1 | 0 |
| Hypothetical | 1 | 1 | 0 |
| Rejected | 1 | 1 | 0 |
| Mention | 0 | 0 | 0 |

The exact identity is

\[
\text{event\_label}=\text{statement}\land\neg\text{qualified}.
\]

The classifier receives a hand-engineered decomposition that completely determines its supervision.

A further untrained control with feedback and template bias zeroed still passed every Gate 1 predicate across the three seeds.

### Is genuine learning occurring?

**Yes, but the learned improvement is primarily confidence, admission strength and rejection behavior.**

The CPU training replay showed nonzero parameter changes, decreasing losses, mean fork admission increasing from approximately 0.173 to 0.923, and quoted-proposal admission falling to zero. The trained result has substantially stronger margins.

Nevertheless, learning is unnecessary for satisfying the registered primary acceptance criteria.

### Required P0 remediation

1. Retain the present initialization as an explicitly labeled analytic or oracle-factorization control.
2. Independently randomize the trainable projections and remove the preset high transport gain from the learned arm.
3. Replace `statement` and `qualified` with learned embeddings of raw context and template inputs. Embedding the existing `Context.ASSERTION` enum alone would preserve a one-token label spoiler.
4. Retain the explicit entity/relation/object factorization permitted by the locked Phase I specification.
5. Record step-zero, frozen-weight and trained evaluations on identical held-out episodes. Establish that the learned arm crosses Gate 1 through optimization.

The plan permits explicit Phase I factorization at `md/MEIS_v2_1_remapkv_plan.md:100–103`. The P0 concerns the evidentiary claim that this experiment demonstrates learning.

---

## 2. Mathematical fidelity and Gate 0

### Formula-by-formula verification

| Mathematical contract | Implementation | Finding |
|---|---|---|
| Exact signed normalization | `core.py:21–26` | PASS |
| Full Gram, Cholesky solve, subunit and zero-key support | `core.py:29–42,90–102` | PASS |
| Weighted Gram update | `core.py:123–126,218` | PASS |
| Guarded empty-prediction innovation | `core.py:53–66` | PASS |
| Deadzone gate, invalid masks, no activity floor | `core.py:69–87` | PASS |
| Mode S dynamic read-before-write | `core.py:144–200` | PASS |
| Mode W damping and chronological WY | `core.py:203–237` | PASS |
| Frobenius projection and bound | `core.py:105–110`, `tests/test_gate0_math.py:197–212,367–383` | Formula PASS |
| Exact residual simulator | `core.py:240–253` | PASS |
| Same-space NoPE routing and fine attention | `core.py:263–307` | PASS |
| InfoNCE restored-target masking | `core.py:310–331`, `phase1_experiment.py:261–273` | PASS |
| Single-write \(\Delta m(q)\) and collateral bound | `core.py:334–358` | PASS |

The lower-triangular PyTorch solve is correct. It solves the **transpose** of the specified upper-triangular system

\[
E(I+U\operatorname{diag}\alpha)
=(V-M_0K)\operatorname{diag}\alpha.
\]

There is no recurrence inversion or division by a zero gate.

### Independently reproduced numerical results

| Test | Measured error | Requirement |
|---|---:|---:|
| FP64 WY | 7.1054 × 10⁻¹⁵ | <10⁻¹⁰ |
| FP32 WY | 2.3842 × 10⁻⁶ | <10⁻⁵ |
| FP32 WY against independent FP64 bounded loop | 3.6054 × 10⁻⁶ | <10⁻⁵ |
| Worst smooth finite-difference relative error | 1.8457 × 10⁻⁹ | <10⁻⁴ |
| Residual simulator | 7.9936 × 10⁻¹⁵ | Numerical equivalence |
| Margin identity | 2.2204 × 10⁻¹⁵ | Numerical equivalence |

The separately logged 4,096-write FP32 drift also reproduced, including Gram drift of \(6.5123\times10^{-5}\).

### P0-03 — Mixed-batch bitwise no-op violation

`core.py:169–173,208–220,229–236` checks zero admission across the entire batch.

I reproduced the following finite FP64 counterexample in Mode S, Mode W and the sequential reference.

- Two scalar states initialized with \(M=G=[-0.0,0.0]\).
- Unit keys and values, \(\alpha=[0,1]\), \(\rho=1\).
- The inactive state's `-0.0` becomes `+0.0` in both matrices.
- Evaluated alone, that same inactive state retains its original bytes.

`tests/test_gate0_math.py:158–178` covers an entirely inactive batch and misses this case.

The numerical retrieval effect is negligible. The severity follows the explicit **bitwise** contract and training blocker at locked plan `:185–189`, interpreted per independent state.

**Fix:** preserve inactive state bytes per batch element and add mixed-active/inactive signed-zero regression tests.

---

## 3. P1 — Optimization, shortcuts and experimental controls

### P1-01 — `_mode_s_spans` is conditionally equivalent

**References** — `phase1_experiment.py:142–201`, `tests/test_benchmark_phase1.py:307–336`.

In exact arithmetic, the optimization is valid under its current zero damping, \(\rho=1\), closed-background assumptions. It evaluates every background admission and falls back when one opens. It does not read the gold event-label tensor.

I nevertheless reproduced two edge cases.

| Constructed case | Dense Mode S | Optimized spans |
|---|---:|---:|
| Prediction norm near innovation guard | 1.001181 × 10⁻⁶ | 9.995631 × 10⁻⁷ |
| Resulting background admission | 0.159441 | 0 |
| Selected page | 1 | 7 |
| Syntax gradient at deadzone equality, separate test | −0.647850 | −0.630539 |

The first case arises from FP32 batched-versus-single-vector arithmetic crossing the discontinuous innovation guard at `core.py:62–66`. The second arises from clamp boundary gradients and skipped state transitions at `core.py:82,169–171`.

I found no evidence of either case in the replayed training trajectory. Across 4,696,704 training background candidates, the maximum background logit remained below −0.315.

**Fix:** introduce dense fallback near both numerical decision boundaries and define a consistent zero-gate subgradient. Add regression tests for both cases.

### P1-02 — Two-hop evaluation supplies an oracle operation depth

`benchmark.py:233–237,269–270` constructs the intermediate alias representation and supplies `two_hop`. `phase1_experiment.py:103–109` selects one or two memory reads using that flag.

The second read uses the predicted intermediate representation. No gold destination is supplied.

However, the operation depth is explicitly given, and the intermediate representation is aligned with the initial binding projection.

In the trained CPU replay, forcing one hop reduced revised accuracy to **3/384** and paired success to **0/384**.

**Classification:** legitimate as an explicitly declared Phase I oracle-depth diagnostic. It supplies insufficient evidence of learned hop-count inference.

### P1-03 — Rank-1 negative control is overly constrained

**References** — `benchmark.py:239–270,320–324`, `phase1_experiment.py:510–517,571–576`, locked plan `:69–71`.

The compatible construction is geometrically valid. The incompatible permutation genuinely requires opposite swaps between the same two pages under identical positive correction coefficients.

The weakness is that every global target uses the **same address probe**. Therefore all correction rows are identical for arbitrary state differences.

The SVD additionally compares the two worlds after different writes.

In my CPU replay of all 768 compatible and incompatible episodes:

- The actual within-world pre/post write state change had rank 1.
- The cross-world state difference had rank 2.
- The target correction rows were identical in every episode.

The recorded rank-one score shift is consequently guaranteed by the repeated-probe construction.

The observed 100% compatible success and 50% incompatible revised accuracy are consistent with the intended special case. The acceptance logic also admits rank-zero incompatible failures and requires only one successful compatible episode.

**Fix:** measure the actual pre/post elementary write, use distinct positively aligned probes, verify starting margins and signed crossings, and require a nonzero effect alongside successful controls.

### P1-04 — Zero-decay projection and telemetry are incomplete

Locked plan `:91` specifies Frobenius-ball projection and separate norm-growth and feedback-gradient monitoring for zero-decay ablations.

`phase1_experiment.py:169–170,222–225,235` uses zero decay without a configured projection bound. Lines `329–334,422` record total gradient norm and snapshot state norm only.

Additionally, the all-zero W shortcut bypasses requested projection. With scalar \(M=2\) and radius 1, I obtained 2 when evaluated alone and 1 when batched with an active example.

**Fix:** make the projection policy consistent across execution paths and implement the specified telemetry.

### P1-05 — Premature confirmation

`phase1_experiment.py:679–691` allows three seeds to set `gate1_confirmed=true`.

The locked plan `:140` distinguishes three initial seeds from five confirmation seeds. The ledger contains exactly three at `gate1_S_full.json:19–23,3547–3548`.

**Fix:** distinguish initial protocol completion from five-seed confirmation.

---

## 4. Leakage and intervention audit

| Potential leakage | Finding |
|---|---|
| Payload in recurrent state | None found |
| Payload in address summaries | None found |
| Direct gold tensor passed to model | None found |
| Future-token answer access | None found in ordinary execution |
| Event-label reconstruction | **Confirmed P0** |
| Counterfactual archive mismatch | None found |
| Artificial successful interchange | None found |

`benchmark.py:64–104,326–339` separates payloads, model inputs and supervision. `phase1_experiment.py:119–139` routes using address representations only.

One important caveat is that `value_id` shares the page-index namespace and equals the revised destination at the fork. The model uses it to index an address codebook. I found no direct integer-ID-to-prediction bypass. The prealigned codebook remains part of P0-01.

### Interchange validity

`phase1_experiment.py:344–372` correctly swaps either the correction or the state, reroutes before consulting donor truth, and requires correct starting pages, correct replacements and changed payloads in both directions.

The inert-correction and payload-collision tests at `tests/test_benchmark_phase1.py:339–365` are meaningful safeguards.

**P2-01 — Limited independent causal evidence.** Both worlds share queries, probes, keys and archive. Consequently, either intervention algebraically reconstructs donor routing. Successful interchange largely follows from paired correctness and distinct payloads. The manipulation is genuine, but the two interventions provide little independent causal evidence in this isolated architecture.

---

## 5. Ledger reconciliation

I independently recomputed both JSON ledgers' aggregate statistics, offset-grid reductions and acceptance predicates.

**Zero internal arithmetic mismatches were found.**

| Metric | Saved CUDA mean | Independent trained CPU replay |
|---|---:|---:|
| `D_target` | 10.239127200 | 10.241533201 |
| `D_collateral` | 3.448614730 × 10⁻⁶ | 3.430666084 × 10⁻⁶ |
| `overwrite_margin` | 0.921023573 | 0.921172471 |
| `distractor_zero_fraction` | 1.0 | 1.0 |
| `interchange_success` | 1.0 | 1.0 |
| `gate1_pass.all` | 3/3 | 3/3 |

References — `phase1_experiment.py:375–442,558–578,671–691`, `gate1_S_full.json:3417–3548`.

The metric implementations correctly compute:

- \(D_{\rm target}\) and \(D_{\rm collateral}\) using finite FP64 \(\mathrm{KL}(p_{\rm control}\|p_{\rm revision})\) over target and unaffected queries respectively.
- Exact zero admission over negative event labels, with \(\eta=1\).
- The post-write new-minus-stale binding cosine gap.
- The registered numerical Gate 1 cutoffs.

**P2-02 — Margin naming.** `phase1_experiment.py:400–403,420` measures latent binding cosine margin. Report the deployed page-logit margin separately to cover the routing-margin claim at locked plan `:61–68,147`.

**P2-03 — Stress results require explicit qualification.** Correlated-key paired accuracy averages only **78.125%**, with probe accuracy **74.87%** (`gate1_S_full.json:1076–1083,2197–2204,3318–3325`). Mode W offset ranges are 25, 50 and 62.5 pp for widths 4, 16 and 32 respectively (`:438–440,634–636,1006–1008`). The unrestricted offset result applies to Mode S.

### Reproduction limitation

CUDA was unavailable in the read-only sandbox. I replayed all three complete training and evaluation runs on CPU with PyTorch 2.8.0, using an in-memory bypass of optional TorchDynamo initialization because it attempted to create a temporary directory.

All primary discrete metrics and gate decisions matched. Continuous diagnostics differed slightly. The full replay also differed in one secondary Mode W grid cell and one correlated-key probe result for seed 1 (`gate1_S_full.json:1910,2201`).

The ledger contains no saved checkpoints or per-example logits. Exact bitwise reproduction of the original CUDA computation therefore remains unverified.

---

## 6. Anti-drift and frozen-file integrity

**PASS.**

- No second shell, Quest envelope, four-branch fusion, adaptive fetch-skipping or Option B displacement score was found.
- Frobenius norm reporting is state telemetry.
- The auxiliary Gram matrix is the specified support state.
- All **738 tracked files** across the nine frozen MEIS v1 directories were compared byte-for-byte with `aeec2c0`. **Zero differences.**
- Both package initializers, the smoke ledger and all existing Python bytecode caches were inspected. Cached code matched the corresponding source compilation.
- The implementation package remains untracked in Git. The audit applies to the current workspace snapshot.

Reference — `workflow/ROADMAP.md:7–8,45–49`, locked plan `:98,128–133,214–216`.

---

## Final disposition

```json
{
  "batch": "001",
  "verdict": "FAIL",
  "phase_II_authorized": false,
  "supplied_tests": "46/46 passed",
  "gate0_strict_contract": "FAIL",
  "gate1_numeric_thresholds": "PASS",
  "gate1_untrained_seeds_passing": "3/3",
  "gate1_learned_mechanism_established": false,
  "direct_payload_leakage": false,
  "direct_gold_page_bypass": false,
  "admission_label_spoiler": true,
  "ledger_internal_mismatches": 0,
  "hold_violations": 0,
  "frozen_v1_tracked_files_changed": 0,
  "audit_files_modified": 0
}
```

**Bottom line:** Batch 001 establishes a functioning, analytically initialized address-revision mechanism. The current evidence cannot establish that training learned the mechanism. Resolve the three P0 findings before advancing to Phase II.