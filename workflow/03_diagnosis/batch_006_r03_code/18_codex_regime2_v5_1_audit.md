## 1. Verdict for Launching 4K Option A Screening Canary

**FAIL — P0 = 1, P1 = 4, P2 = 3.**

The adapter mathematics, routing objective, preservation mixture, production oracle page selection and principal intervention calculations pass inspection. However, I reproduced a **previously unreported, punctuation-independent shortcut achieving 100% paired accuracy** on the specified seed-77 panel.

I have treated the two explicitly accepted F3a limitations as exemptions. Neither is counted as a finding.

**Audit execution**

- Inspected the exact `8c433e1..852b7a8` diff and confirmed the current implementation is identical to the pinned source.
- Read-only CPU pytest subset completed with **395 passed, 4 skipped, 37 deselected**.
- Additional BF16/FP32 numerical probes, a reduced-width 28-layer 4K gradient probe and a four-arm tiny smoke completed successfully.
- Production CUDA and the specified Qwen checkpoint were unavailable locally. I could not independently reproduce pretrained seed-77 results.
- No files were modified.

## 2. Itemized Findings

### P0-1 — New deterministic single-world lexical shortcut

**Location** — `remapkv/regime2/stage0a_benchmark.py:121–152,320–325`  
**Test coverage gap** — `remapkv/tests/test_regime2_stage0.py:1251–1331`

Every rejection-first template contains the standalone word `and`. Every confirmation-first template omits it.

The following rule recovers the active vault without interpreting confirmation or rejection semantics.

```python
# Extract the two vault mentions from the directive.
active = mentions[1] if "and" in words else mentions[0]
answer = archive_records[active]
```

I tested this using decoded prefixes with punctuation removed, without access to the other world, design metadata, labels or stored spans.

| Split | Seed 77, 4K | Seed 31, 4K |
|---|---:|---:|
| Train | 64/64 | 256/256 |
| Dev | **64/64** | **256/256** |
| Test | 64/64 | 256/256 |

The rule also achieved 64/64 on each seed-77 16K split.

**Impact** — A single lexical feature identifies the authoritative mention perfectly across splits. This remains exploitable after removing the accepted comma-position cue. There is no evidence yet that Qwen actually uses it.

I classify this as P0 under Turn-8 §4 P0-B because it is an additional perfect semantic shortcut outside the two explicitly accepted exemptions.

**Minimal fix** — Match connective vocabulary across both orders, add a punctuation-stripped lexical shortcut regression test and repeat pretrained oracle verification. Alternatively, explicitly extend the engineering-screen exception to cover this newly demonstrated cue.

### P1-1 — Archive-half placement creates an additional shortcut

**Location** — `stage0a_benchmark.py:255–279,320–325,350`

The initial and revised active vaults always occupy opposite archive halves. Consequently, a non-prior vault in the prior vault's archive half cannot be active.

A single-world heuristic selects the first directive mention unless it is a non-prior vault in the prior vault's half, in which case it selects the second.

| Panel | Paired accuracy |
|---|---:|
| Seed 77, 4K dev | **38/64 = 59.375%** |
| Seed 31, 4K train | 167/256 = 65.23% |
| Seed 31, 4K dev | 163/256 = 63.67% |
| Seed 31, 4K test | 162/256 = 63.28% |

**Impact** — Archive position supplies predictive information independently of directive semantics.

**Minimal fix** — Balance active-record positions marginally while permitting same-half placements. Randomize the revised and third-vault layouts symmetrically and test the combined heuristic.

### P1-2 — Mean-state intervention differs from Turn-8 §3.2

**Location** — `stage0a_runner.py:505–525,556–563,608–610`

The evaluator computes the mean across the evaluation panel, including the evaluated host itself.

```python
all_states = [s for pair_states in panel_states for s in pair_states]
mean_state = State(torch.stack([s.M for s in all_states]).mean(0), ...)
```

For the proposed screen, this uses 128 development-world states.

Turn-8 §3.2 explicitly specifies a fixed training-set mean. The subsequent v5 implementation brief permits an evaluation-panel fallback, which explains the implementation.

**Impact** — The reported result is a valid panel-mean intervention, but it cannot establish the requested training-mean comparison.

**Minimal fix** — Compute a fixed mean from 32 predetermined training pairs using the final checkpoint. Retain the evaluation-panel mean separately if useful.

### P1-3 — Smoke execution does not enforce the screening kill-switches

**Location** — `stage0a_runner.py:282–295,505–595,707–712,734–736,1093–1124`

Three coverage gaps exist.

- Training proceeds through failed copy or composition competence checks. Only implementation integrity and resource checks block `_run_arm()`.
- The returned `gate` is the pilot gate. A production-settings smoke report with 64 development pairs returns `INVALID` because verification requires 1,024 held-out test pairs.
- Trained C0 does not receive `evidence_removed_exact`. The verification-level `stripped_exact` belongs to the frozen sparse reader.

I reproduced training through failed oracle competence on the tiny fixture and reproduced the pilot-gate rejection with synthetic production-settings reports.

**Impact** — The command emits the main stateful screening measurements, but neither `verified` nor `gate` constitutes a §6.3 screening decision. A complete four-arm redaction comparison is unavailable.

**Minimal fix** — Add a dedicated screening evaluator, enforce applicable oracle prerequisites before training and move trained evidence-removal evaluation outside the stateful-only branch.

For the locked panel, the exact screening thresholds translate to:

| Measurement | Required outcome |
|---|---:|
| Copy oracle | ≥55/64 pairs |
| Composition oracle | ≥39/64 pairs |
| Dynamic benefit | ≥2 net pairs |
| Counterfactual shuffle cost | ≥2 net pairs |
| Actual prediction flips | ≥13/128 worlds |
| Unrelated accuracy | ≥52/64 in each world |
| Gap against C0 | At most 3 pairs behind |
| Evidence removed | ≤1/128 worlds |
| Prefix mutations | 0 |

### P1-4 — C3 pilot budget enforcement can fail open with missing metadata

**Location** — `stage0a_runner.py:740–746,880–883,908–910,1085–1086`  
**Test** — `test_regime2_stage0.py:2153–2161`

The generated C3 report correctly records failed request parity. However, `_verification_error()` makes the request-budget map optional.

I reproduced the following using the existing `pilot_rows(candidate="remapkv_hybrid_attn")` fixture with otherwise passing metadata.

| Verification metadata | Gate result |
|---|---|
| Production request-parity map present | `INVALID` |
| Request-parity map absent, row claims parity | **`GO`** |

**Impact** — Incomplete or inconsistent pilot records can bypass the known C3 budget violation. The normal screening runner correctly records the violation.

**Minimal fix** — Require explicit positive request parity for recurrent pilot candidates, or independently recompute parity from the production architecture.

### P2-1 — Confirmed and rejected writer admissions are indistinguishable

**Location** — `stage0a_benchmark.py:343–348,407–410`, `stage0a_runner.py:432–445`

The half-open span arithmetic is correct. However, the F3a directive fits entirely inside one 32-token writer block.

For seed-77 dev pair 0 using `TinyTokenizer`, the clause spans are `[3010,3022)` and `[3022,3029)`. Both map to block 94.

All **128/128** development worlds exhibited identical confirmed, rejected and directive block sets.

**Impact** — The three admission measurements cannot independently identify selective writing of confirmed versus rejected content.

Report the overlap explicitly and consider clause-level attention-pooling mass for C3.

### P2-2 — Packed tiny fixtures expose target codes to the unrelated oracle

**Location** — `stage0a_benchmark.py:258–263,335,397–400`, `stage0a_runner.py:222–223`

At default 256, 512 and 1,024-token fixture lengths, both candidate-page tuples equal `(1,2,3)`.

The unrelated oracle consequently sees the target records in these fixtures. The 4K and 16K production layouts correctly maintain disjoint page sets.

### P2-3 — Decode timing includes stateful-only instrumentation

**Location** — `stage0a_runner.py:245–249,543–546,626`

The timed baseline decode captures logits, stacks page scores, recomputes top-K and sorts indices for C1–C3. C0 skips this work.

**Impact** — `decode_ms_per_tok` is slightly biased against stateful arms. Accuracy and intervention measurements remain unaffected.

## 3. Mandatory Checklist

| # | Audit item | Status | Evidence |
|---|---|---|---|
| 1 | Frozen file integrity | **PASS** | Both SHA-256 values match at both pinned commits and in the working tree. No v1 paths changed. |
| 2 | Hybrid readouts, pooling, residual controls | **PASS for screen** | Exact hybrid formula, intact static pathway, normalized residual input and correct nominal pooling FLOPs. C3 pilot metadata caveat in P1-4. |
| 3 | Late routing loss and preservation mixture | **PASS** | Correct final-eight-layer selection, eligible competitors, gold exclusion, independent pair permutation and batch scaling. |
| 4 | Multi-page attention and oracles | **PASS at 4K/16K** | Gathered deduplication and production page sets correct. Packed-fixture exception in P2-2. |
| 5 | State diagnostics and smoke coverage | **PARTIAL** | Core calculations pass. Mean-state source, screening enforcement and diagnostic interpretation require qualification. |
| 6 | F3a benchmark | **FAIL** | Physical layout, balance, spans and payload edits pass. Additional lexical and layout shortcuts reproduced. |

### 1. Frozen integrity

| File | Verified SHA-256 |
|---|---|
| `remapkv/phase2_benchmark.py` | `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98` |
| `remapkv/core.py` | `11373479b67647baf5dd66e9df61fb89da8685125703c4def9e31afe3605ae76` |

The full commit range contains 31 changed paths, including 13 archived run files and 14 workflow documents. The implementation commit `852b7a8` itself changes exactly the four specified files.

### 2. Readout and resource verification

`rope_adapter.py:550–579,856–885,902–910` implements the requested static-plus-dynamic formula correctly. With `M=0`, the bias-free dynamic projection vanishes and the trained `out(probe(z))` survives exactly.

All six trainable arms produced **0.0 maximum logit difference** against dense and sparse references in independent FP32/BF16 fixture checks, including the reduced-width 28-layer 4K BF16 probe.

The runtime verification accepts BF16 differences up to `0.01` at lines 205–210, although the measured differences were exactly zero.

| Arm | Parameters | 4K nominal adapter FLOPs | Request parity |
|---|---:|---:|---|
| C0 | 688,128 | 44,040,192 | Static exemption |
| C1 | 686,485 | 53,816,576 | True |
| C2 | 686,513 | 53,816,576 | True |
| C3 | 688,049 | 66,399,488 | **False** |

C3 correctly charges 3,072 additional projection FLOPs per prefix token. Its nominal request overhead is 23.38% at 4K and 60.28% at 16K.

Pooling gradients passed for lengths 7, 64 and 71, covering partial-only, full-block and mixed-tail inputs.

### 3. Routing and training

`stage0a_runner.py:32–87,322–381` passes.

At 4K, the eligible page IDs are precisely `1..55`. Sink page 0 and local pages `56..63` are excluded.

The 28-layer probe confirmed direct routing gradients only on layers 20–27, with exactly zero sink/local score gradients. Earlier adapter parameters can still receive indirect gradients through downstream hidden representations, as expected.

The preservation mixture correctly accumulates

\[
\frac{0.75L_{\mathrm{target}}+0.25L_{\mathrm{preserve}}}{B}
\]

per world, with separate backward passes over the same frozen prefix. The proposed run uses 500 independently permuted pairs comprising 1,000 training worlds.

### 4. Oracle correctness

`rope_adapter.py:196–210,244–284` correctly masks repeated pages, negative padding, sink overlap and local-window overlap.

| Oracle | Forced remote pages |
|---|---|
| Copy | Directive and gold |
| Assisted | Directive, gold and two distractors |
| Composition | Directive and all three target candidates |
| Unrelated composition | Initial binding and all three unrelated candidates |

The two-page copy definition follows the updated v5.1 specification. Composition uses identical page sets across worlds.

Production unrelated pages contain no target payloads. Dense causal prefill can still encode earlier information indirectly, as acknowledged in Turn-8.

### 5. Diagnostic arithmetic

The following calculations pass inspection and targeted probes.

- Fresh online KV for every intervention.
- Correct opposite-world and cyclic same-side cross-history donors.
- Full four-token prediction flips and donor redirection, excluding unchanged stale predictions.
- Pair-level losses and gains without cancellation.
- First-answer-token logit distances and sorted top-K set comparisons.
- Fixed normalized host input for projected correction differences before and after BF16 addition.
- Correct post-directive writer snapshots and query-time geometry.

The boundary calculation at `stage0a_runner.py:515` is correct.

```python
(world.directive_end - 1) // BLOCK
```

Writer snapshots matched independently truncated writes at blocks `0, 15, 16, 80, 94, 127`. No off-by-one or stale-state defect was reproduced.

### 6. Benchmark construction

The seed-77 layout probes passed across all three splits.

| Property | 4K | 16K |
|---|---:|---:|
| Archive record count | 16 | 32 |
| Initial binding page | 35 | 143 |
| Far directive page | 40 | 160 |
| Near directive page | 47 | 191 |
| Minimum tokens after directive page | 1,024 | 4,096 |
| Binary-factor balance, 32 pairs | 16/16 | 16/16 |
| Binary-factor balance, 64 pairs | 32/32 | 32/32 |

All 112 vault names and 115 entity names are disjoint. Archive swapping and redaction preserve directive content, unrelated answers and all positions outside the two target payload spans.

---

**Launch recommendation — HOLD pending disposition of P0-1.** The implementation is mechanically sound enough for an engineering screen once the additional lexical shortcut is repaired or explicitly accepted. The 24-shard pilot remains unqualified.