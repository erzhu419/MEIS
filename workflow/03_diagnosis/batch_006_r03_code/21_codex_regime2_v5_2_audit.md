# 1. Launch verdict

## **FAIL — P0 = 2, P1 = 3, P2 = 2**

**Hold the Turn-9 §7.1 factorial launch.**

Audited `852b7a8..486a353` on `meis-v2-concentric-kv`, including all four modified Python files and the Turn-9 specification.

Two independent launch blockers remain:

- The repaired benchmark still admits perfect nonsemantic selection rules.
- The newly available seed-78 development verification reports **48/64 copy and 9/64 composition**, below both mandatory thresholds.

The dual-prefill isolation, smooth gate, CUDA Graph weight refresh, fixed-state interventions and longitudinal telemetry passed my implementation checks.

No repository files were modified. No factorial or cluster jobs were launched.

# 2. Itemized findings

## P0-1 — Perfect lexical shortcuts survive the symmetric templates

**Location:** [stage0a_benchmark.py:118–140](remapkv/regime2/stage0a_benchmark.py#L118), [384–394](remapkv/regime2/stage0a_benchmark.py#L384), [test_regime2_stage0.py:1365–1381](remapkv/tests/test_regime2_stage0.py#L1365), [1453–1478](remapkv/tests/test_regime2_stage0.py#L1453).

The original `and`, `active/valid`, `now`, punctuation and anonymized clause-length shortcuts are repaired. However, the broader zero-shortcut guarantee fails.

I independently loaded the [official Qwen2.5-1.5B-Instruct tokenizer](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/tokenizer.json) into memory and evaluated seed 78 at 4K.

### Native token-ID shortcut

Select the vault whose status verb has the **smaller Qwen token ID**.

| Split | Positive / negative token IDs | Paired accuracy |
|---|---|---:|
| Train | 11792 / 17551, 4091 / 18758 | **64/64** |
| Dev | 11666 / 27444, 10774 / 26200 | **64/64** |
| Test | 17827 / 12226, 34263 / 12575 | 0/64 |

The shortcut transfers perfectly from training to the exact development split used by the factorial.

### Independent character-based shortcuts

After anonymizing both vault mentions, extract the two status verbs.

| Selection rule | Train | Dev | Test |
|---|---:|---:|---:|
| More distinct letters, ties choose first | 48/64 | 48/64 | 48/64 |
| More occurrences of `[aot]` | **64/64** | **64/64** | **64/64** |
| Alphabetically earlier verb | 32/64 | **64/64** | 32/64 |
| First mention | 32/64 | 32/64 | 32/64 |

The `[aot]` rule is a post-hoc counterexample derived from the six verb pairs. It also scores exactly 32/32 on every aligned half-panel.

The existing tests erase verb identity when constructing structural signatures. Consequently, these rules escape detection.

**Impact:** A writer can identify the authoritative vault without learning authorization semantics. This compromises the intended semantic interpretation of E3. It does not establish that Qwen actually uses these shortcuts or that the archive-copy operation is bypassed.

**Minimal fix:** Counterbalance lexical and tokenizer-dependent features across authorization roles. Add native-tokenizer regression tests for token-ID ordering, distinct-character counts and spelling-based selection. A stronger design would make authorization depend on a separately randomized relational cue.

---

## P0-2 — Actual development oracle competence fails

**Location:** [stage0a_runner.py:315–375](remapkv/regime2/stage0a_runner.py#L315), [1534–1553](remapkv/regime2/stage0a_runner.py#L1534).

During the audit, new untracked verification artifacts appeared in the shared workspace.

| Accessible-directive metric | Required | Dev observed | Test observed |
|---|---:|---:|---:|
| Copy oracle | 55/64 | **48/64** | 52/64 |
| Composition oracle | 39/64 | **9/64** | 14/64 |
| Verification passed | True | **False** | False |

Evidence:

- [Development verification, lines 204–229](remapkv/runs/regime2_stage0a/verify_v5_2_4k_s78/dev/verify_4k_s78_dev_64p.json#L204)
- [Test verification, lines 204–229](remapkv/runs/regime2_stage0a/verify_v5_2_4k_s78/test/verify_4k_s78_test_64p.json#L204)

These artifacts are outside the pinned Git diff and contain no source commit identifier. I therefore treat them as additional launch evidence with unverified commit provenance.

I replayed the recorded development verification values through the current runner's pretraining decision logic. It correctly raised:

```text
RuntimeError: accessible-directive oracle competence failed before training
(copy=0.75, composition=0.140625)
```

The feasibility evaluator also returned `DIAGNOSTICALLY_INADEQUATE`.

**Impact:** The authorized experiment fails its competence prerequisite independently of the lexical finding.

**Minimal fix:** Repair the accessible-directive benchmark and repeat the exact seed-78 development verification. Do not use `--allow-unverified-oracle` to launch the interpreted factorial.

---

## P1-1 — Residual single-world mention-frequency bias

**Location:** [stage0a_benchmark.py:384–390](remapkv/regime2/stage0a_benchmark.py#L384), [test_regime2_stage0.py:1486–1519](remapkv/tests/test_regime2_stage0.py#L1486).

The existing `most_frequent` heuristic selects the most frequently mentioned directive vault across the prefix, breaking ties toward the first mention.

I reproduced the following results on every split:

| Metric | Result |
|---|---:|
| Control | 64/64 |
| Revision | 16/64 |
| Pooled single-world | **80/128 = 62.5%** |
| Paired | 16/64 |

The tests check paired hits for this heuristic, which conceals its marginal advantage.

The underlying entity-order repair itself passes. The target project appears first exactly 16/32 times. However, the target always uses `initially used`, while the unrelated entity always uses `officially uses`.

**Impact:** A residual frequency bias remains, and the task continues to support the single-update-register interpretation identified by Turn-9.

**Minimal fix:** Balance prior-vault inclusion and grammatical roles across rejection conditions. Add marginal and paired frequency regressions separately.

### Prescribed archive-half heuristic — PASS

The specific P1-1 placement repair succeeds.

| Measurement | Result |
|---|---:|
| Early/early, early/late, late/early, late/late per 32 pairs | 6 / 10 / 10 / 6 |
| Target-first initial binding | 16/32 |
| Combined prior-half, pooled | 70/128 = 54.6875% |
| Combined prior-half, paired | 26/64 = 40.625% |

All three splits satisfy the prescribed pooled ≤56% threshold.

---

## P1-2 — Factorial merge accepts uncertified request budgets

**Location:** [stage0a_runner.py:946–1001](remapkv/regime2/stage0a_runner.py#L946), [1273–1278](remapkv/regime2/stage0a_runner.py#L1273), [1403–1421](remapkv/regime2/stage0a_runner.py#L1403).

The pilot `_verification_error()` correctly fails closed through `_request_certified()`.

The factorial `screen_gate` follows a different validation path and checks aggregate `resource_parity` without independently requiring recurrent request certification.

Using the supplied `_screen_rows()` fixture and in-memory JSON merging:

| Injected condition | Observed result |
|---|---|
| Missing certification maps | `GO` |
| E3 report and verification explicitly certify `remapkv_hybrid=False` | `GO` |

Both returned `verified=True` when the aggregate parity flag remained true.

Normally generated rows derive aggregate parity correctly at lines 1512–1513. The defect concerns independent validation of merged evidence.

**Impact:** Incomplete or inconsistent resource metadata can receive a factorial GO.

**Minimal fix:** Require `_request_certified()` on every recurrent factorial row and its corresponding verification record. Reject missing, false and non-boolean certifications.

---

## P1-3 — Impossible intervention results can pass the merged feasibility gate

**Location:** [stage0a_runner.py:1024–1036](remapkv/regime2/stage0a_runner.py#L1024), [1287–1316](remapkv/regime2/stage0a_runner.py#L1287), [1383–1400](remapkv/regime2/stage0a_runner.py#L1383).

The numerical Turn-9 §7.2 kill-switch thresholds are correctly transcribed. The report consistency checks remain incomplete.

I independently injected the following contradictions into the passing factorial fixture.

| Injected contradiction | Result |
|---|---|
| 91/128 prediction flips with perfect swap exchange | `GO` |
| E3 full 26/64, shuffled 13/64, reported lost 13 and gained 0 | `GO` |
| C0 fresh-payload paired accuracy = 1.0 | `GO` |
| E3 fresh paired accuracy = 22.11/64 | `GO` |

Exact prediction permutation requires an even flip count. With distinct answers, it also requires:

\[
N_{\mathrm{lost}}=N_{\mathrm{full}},\qquad
N_{\mathrm{gained}}=N_{\mathrm{shuffled}}.
\]

A deterministic state-blind C0 cannot solve both worlds after fresh rebinding.

**Impact:** The merge path can certify mathematically impossible evidence. I found no indication that the ordinary execution path actually produced these contradictions.

**Minimal fix:** Validate integer outcome counts, even flip counts, exact lost/gained identities, and state-blind invariants across every C0 intervention. Require the corresponding measurements in merged reports.

---

## P2-1 — C0 loss-floor enforcement is slightly weaker than requested

**Location:** [stage0a_runner.py:464–471](remapkv/regime2/stage0a_runner.py#L464), [1291–1294](remapkv/regime2/stage0a_runner.py#L1291).

The implementation correctly accumulates complete paired batches and records their arithmetic mean.

The mathematical lower bound is:

\[
0.75\frac{\log 2}{4}=0.12996509635\ldots
\]

Both runtime and screening checks subtract `1e-4`. I confirmed that a reported mean of `0.129900` receives `GO`.

The earlier implementation prompt explicitly permitted this tolerance. The current audit requests the stricter threshold.

**Impact:** A small sub-floor interval escapes detection.

**Minimal fix:** Enforce the requested `0.129965` consistently, with any numerical tolerance separately documented and tested.

---

## P2-2 — Step-0 verification permits nonzero differences

**Location:** [stage0a_runner.py:231–258](remapkv/regime2/stage0a_runner.py#L231), [892–911](remapkv/regime2/stage0a_runner.py#L892).

The production verification uses an accessible-directive prefix and permits BF16 differences up to `0.01`.

An injected maximum difference of `0.0078125` passed the factorial merge.

My direct masked-eviction CUDA comparisons nevertheless produced **exactly 0.0** for both gates, both worlds, dense and sparse readers, and FP32/BF16.

**Impact:** The present implementation passes the measured equivalence check, but the automated certification is weaker than the requested exact invariant.

**Minimal fix:** Add an explicit evicted Step-0 comparison and require zero maximum difference when certifying this invariant.

# 3. Mandatory checklist

| Item | Verdict | Audit evidence |
|---|---|---|
| **1. Frozen file integrity** | **PASS** | Both SHA-256 values match. All 48 baseline archived JSONs are byte-identical. Frozen MEIS v1 directories have no tracked changes. |
| **2. P0-A symmetric templates** | **FAIL** | Named structural shortcuts repaired. Perfect transferable token-ID and character-based shortcuts remain. |
| **2. P0-B initial order** | **PASS** | Exactly 16/32 and 32/64 target-first. Single-register limitation remains. |
| **2. P1-1 archive placement** | **PASS** | Same-half placements restored. Combined pooled heuristic 54.6875%. |
| **2. P1-2 training mean** | **PASS** | Final-checkpoint training indices 0–31, same directive mode, both worlds, independent of evaluation examples. |
| **2. P1-3 trained C0 redaction** | **PASS** | `evidence_removed_exact` runs for every trainable arm. |
| **2. P1-3 oracle prerequisite** | **FAIL for launch** | Default enforcement works. Available development report fails both thresholds. |
| **2. P1-3 feasibility evaluator** | **PARTIAL** | All §7.2 numerical thresholds correct. Contradictory merged evidence can pass. |
| **2. P1-4 request parity** | **PARTIAL** | Pilot fails closed. Factorial merge still accepts uncertified per-arm budgets. |
| **3. Branch A neutral decoder** | **PASS** | Complete equal-width page replacement, shared KV, unchanged positions and online exclusion. |
| **3. Branch B redacted writer** | **PASS** | All archive codes masked. Bitwise-common pre/post writer features. Writer KV discarded. |
| **3. Routing and fine attention** | **PASS** | Exclusion precedes page reduction and ranking. Directive routing gradient is zero. |
| **3. Fixed-state evidence interventions** | **PASS** | Original state objects reused. Every archive code freshly rebound within the split. |
| **3. State-blind invariants** | **PASS at runtime** | C0, zero and mean yielded 0/64. Swap exchange yielded 128/128 in the independent fixture. |
| **3. Paired loss floor** | **PARTIAL** | Correct accumulation with a looser `1e-4` enforcement tolerance. |
| **4. Smooth gate** | **PASS** | Correct magnitude, invalid-block masking and shared transition across both solvers. |
| **4. CUDA Graph replay** | **PASS** | Actual GPU replay across eight chunks and two optimizer updates confirmed live weights and correct gradients. |
| **5. Longitudinal telemetry** | **PASS** | All requested steps and metrics implemented. Probe noninterference confirmed experimentally. |

## 3.1 Frozen integrity details

| File | Verified SHA-256 |
|---|---|
| `remapkv/core.py` | `11373479b67647baf5dd66e9df61fb89da8685125703c4def9e31afe3605ae76` |
| `remapkv/phase2_benchmark.py` | `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98` |

The complete Git range contains 25 changed paths, including the four Python files, five newly archived v5.1 JSONs and workflow documentation. Existing archived JSONs remain unchanged.

The four-file Python diff passes `git diff --check`. The broader range contains two trailing-whitespace findings in an archived Markdown audit.

## 3.2 Dual-prefill isolation

Inspected [rope_adapter.py:897–949](remapkv/regime2/rope_adapter.py#L897), [stage0a_benchmark.py:518–587](remapkv/regime2/stage0a_benchmark.py#L518) and [stage0a_runner.py:654–847](remapkv/regime2/stage0a_runner.py#L654).

Independent checks confirmed:

- One shared neutral decoder host across both worlds.
- Exact preservation of the 4,096-token prefix and RoPE positions.
- All 16 archive payloads redacted per 4K pair.
- Disjoint fresh payload sets with updated target, stale and unrelated labels.
- Identical writer features outside the complete directive page.
- Fresh online KV for each greedy intervention.
- Original state identity preserved during fixed-state redaction and rebinding.
- Gold page IDs confined to routing supervision and diagnostic oracle selection.

The native tokenizer checks covered **1,536 directives** and **3,072 archive records** across the three splits.

I found no direct directive, payload, oracle-flag, target-page-ID or question leakage across the prescribed evicted boundary.

## 3.3 CUDA Graph and optimizer replay

**Hardware actually tested:** NVIDIA GeForce RTX 4060 Laptop GPU, PyTorch `2.8.0+cu128`.

Inspected [rope_adapter.py:424–558](remapkv/regime2/rope_adapter.py#L424).

The private-stream `weight_buf` implementation is correct:

- Warmup and capture use the private parameter clone.
- `Chunk.forward` receives the current live parameter.
- Every forward replay copies the current weight.
- Backward reconstructs each chunk using its saved inputs and weight.
- Returned gradients follow the correct input ordering.
- Graph specialization includes stream, batch, gradient mode, diagnostics mode, gate, shape and dtype.

I exercised 128 writer blocks using eight captured chunks, with two actual AdamW updates between repeated evaluations.

| Comparison | Hard | Smooth |
|---|---:|---:|
| Maximum forward `M,G,P` difference | 0.0 | 0.0 |
| Maximum first-six-input gradient difference | 0.0 | 0.0 |
| Maximum weight-gradient difference versus unchunked eager | 2.24×10⁻⁸ | 1.12×10⁻⁸ |
| All seven gradients versus identically grouped eager reference | **Bitwise identical** | **Bitwise identical** |
| Updated weight changes subsequent state | Yes | Yes |

The tiny weight-gradient differences against unchunked eager execution arise from floating-point summation order. Matching the chunk accumulation order eliminated them completely.

**No stale-weight defect reproduced.**

The smooth and hard gates both mathematically produce \(1/6\) at zero. Their FP32 evaluations differ by one rounding unit, while Step-0 model logits remain exactly identical.

## 3.4 Telemetry and execution evidence

Inspected [stage0a_runner.py:424–485](remapkv/regime2/stage0a_runner.py#L424) and [536–612](remapkv/regime2/stage0a_runner.py#L536).

The configured 250-step schedule is exactly:

```text
0, 1, 5, 10, 25, 50, 100, 250
```

All six regions, admission statistics, state norms, hybrid query components and requested gradient norms are represented. Gradients are measured before clipping and optimizer updates.

Independent telemetry-enabled versus disabled six-update CPU comparisons across all four hybrid conditions produced identical adapter parameters, AdamW state, final losses and Python/Torch RNG states. CUDA probe checks also preserved RNG state under both solver paths.

### Test execution summary

| Verification | Result |
|---|---|
| Read-only CPU Stage 0A tests | 458 passed, 4 CUDA-only skipped |
| Additional file-dependent tests using in-memory paths | 38 passed |
| Targeted CUDA writer, replay and prefill tests | 5 passed |
| Independent 64-pair tiny-model eviction check | Passed |
| Official tokenizer structural checks | Passed |
| Independent anti-shortcut checks | **Failed** |
| Actual pretrained development competence | **Failed in available verification artifact** |

The read-only harness disabled unused Torch distributed temporary-module generation and used memory-backed paths for file-dependent tests. I did not independently rerun the pretrained 1.5B oracle or the 250-step factorial.

---

**Final recommendation:** Hold E0–E3 and C0. Repair the lexical benchmark, restore accessible-directive oracle competence, and close the factorial report-validation gaps before launch. The CUDA Graph and dual-prefill implementations do not currently warrant a redesign.