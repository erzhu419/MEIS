VERDICT: FAIL_P0_OPEN

# MEIS v4 Wave 3 — Tier-L Pass 1 Audit

**Audited revision:** `3dc43d8c4f1a685d02fb5310da5c3de02fc1eda3`  
**Protected baseline:** `744ff24`  
**Scope:** All Wave 3 Python modules under `hegelkv/v4/w3/`  
**Repository modifications:** None

## 1. Executive summary

| Category | Result |
|---|---:|
| P0 — Blocking scientific correctness | **1** |
| P1 — Significant correctness or integration gaps | **4** |
| P2 — Nonblocking reporting and numerical issues | **4** |
| Protected-path violations | **0** |
| Wave 3 automated tests | **150 passed** |
| Track 7 CPU integration | All five stages exercised |
| Qwen2.5 GPU execution | Unverified — CUDA unavailable |
| Forged-artifact counterexamples classified as P0 | **0** |

The blocking finding is a reproducible wrong-denominator error in Track 8B's subtree false-positive reporting. It occurs on ordinary packed R5 simulator output and requires no artifact manipulation.

I found no demonstrated blocker involving dropped-token leakage, incorrect physical-frame replay, router access to gold metadata, hard shadow hops, detached chart balancing, incorrect 105-pair reduction, or unfrozen T6 comparison gates.

### Protected-path verification

Both the committed changes and the current working-tree changes were checked against `744ff24`.

| Protected path | Result |
|---|---|
| `remapkv/` | PASS |
| `paper*/` | PASS |
| `phase*/` | PASS |
| `hegelkv/interface.py` | PASS |
| `hegelkv/__init__.py` | PASS |
| `hegelkv/modules/` | PASS |
| `hegelkv/quotient/` | PASS |
| `hegelkv/sota_bench/` | PASS |
| `hegelkv/executor.py` | PASS |
| `hegelkv/train_eval.py` | PASS |
| `hegelkv/r6_qwen_adapter.py` | PASS |

**Protected boundary is clean.** No tracked or untracked changes were present in the audited source paths.

### Verification performed

- Executed the complete `hegelkv/tests/test_w3_*.py` suite with bytecode generation and pytest caching disabled.
- Executed production Track 7 runner paths using the repository's tiny HuggingFace Qwen2 model.
- Exercised real generated R6, R5, R4 and bounded-probe inputs.
- Tested Qwen2 grouped-query configurations matching the published 1.5B and 3B head dimensions.
- Exercised long-archive serving at 65,536, 131,072 and 262,144 tokens.
- Inspected existing public benchmark results to verify realized prefix-length variation.

The environment provided PyTorch `2.8.0+cu128` and Transformers `5.10.1`. CUDA was unavailable. Full pretrained Qwen2.5 checkpoints and raw public KU/NoLiMa datasets were unavailable for independent end-to-end execution.

All file references below are relative to `hegelkv/v4/w3/` unless otherwise specified.

---

## 2. Blocking finding

### P0-01 — Subtree FPR reports zero when the negative population is empty

**Locations**

- `run_t8b_joint.py:175–182`, specifically line **180**
- `joint_bloom.py:584–599`
- Generator evidence in `hegelkv/bench_suite.py:666–674,688–690,712–718`

**Severity:** P0 — Real wrong denominator in a requested scientific metric.

The reducer currently computes:

```python
"subtree_fpr_by_depth": {
    d: fp / max(1, absent)
    for d, (fp, absent) in fpr_counts.items()
}
```

The underlying `subtree_counts()` calculation correctly counts false positives and absent-query opportunities.

The error occurs when converting those counts into rates.

Packed R5 generation always inserts the queried address into the archive. Consequently, the root contains the target address, leaving **zero negative opportunities at depth zero**.

#### Reproduction

I evaluated `Exact1024` with the real packed R5 generator using:

- `Config(width=64, state_dim=32, top_pages=2)`
- Evaluation seed `401`
- Development split
- Sequence length `4096`
- One matched pair
- Zero training steps

The observed result included:

| Depth | False positives | Absent opportunities | Reported FPR | Correct FPR |
|---:|---:|---:|---:|---|
| 0 | 0 | 0 | `0.0` | Undefined |
| 1 | 0 | 12 | `0.0` | `0.0` |
| 2 | 0 | 156 | `0.0` | `0.0` |
| 3 | 0 | 732 | `0.0` | `0.0` |
| 4 | 0 | 3012 | `0.0` | `0.0` |

The root's `0/0` becomes `0/1`. This makes an unmeasured depth appear to have demonstrated perfect specificity.

The problem applies across sketch arms because the negative population comes from the same generator and public-address truth calculation.

**Scientific impact:** Depth-wise false-positive comparisons contain a fictitious numerical observation. The underlying Bloom directory, prediction logits, HV15 and dH15 calculations are unaffected.

**Minimal surgical fix**

```python
"subtree_fpr_by_depth": {
    d: fp / absent if absent else None
    for d, (fp, absent) in fpr_counts.items()
}
```

Preserve the raw count fields. Update `hegelkv/tests/test_w3_joint_bloom.py:332` to check zero FPR only at depths having positive denominators and explicitly assert `None` elsewhere.

This finding meets the requested P0 boundary because an unmodified production evaluation generates the erroneous rate deterministically.

---

## 3. P1 findings

### P1-01 — Carried BASE accounting can overstate grounding available to G2

**Locations**

- `joint_bloom.py:553–554`
- `joint_bloom.py:558–572`
- `joint_bloom.py:623–642`

**Severity:** P1 — Incorrect diagnostic interpretation of real carried evidence.

The execution path reinjects a cached G1 BASE into a newly routed G2 request only when the model uses `ConditionalAllocator`.

The offline audit applies a broader condition:

```python
b = cached_hits[:, :, 1:, 1].any(2)
...
"do_without_cached_base": do & ~b
```

A BASE attached to a reused G1 can therefore suppress the ungrounded-DO diagnostic even when the newly executed G2 cannot consume that BASE.

#### Reproduction

Real packed R5 development batch:

- Arm `Exact1024`
- Sequence length `4096`
- Model seed `401`
- Batch size four matched pairs
- Generator seed `(401 << 32) + 1_000_002`
- Zero-based row `1`
- Preference `[1, 0, 0]`

Observed page roles and attachments:

| Quantity | Value |
|---|---|
| Detail page | 224 |
| BASE page | 158 |
| Override page | 85 |
| Reused G0/G1 attachments | `[224, 158]` |
| Fresh G2 attachments | `[224, 85]` |
| BASE supplied to fresh G2 | No |
| Reported `do_without_cached_base` | `False` |

The BASE remains valid for G1, but the nonconditional fresh G2 path returns from `_gather()` before the cached BASE injection.

**Impact:** The audit can undercount DO allocations lacking the grounding required for G2. Physical purchase accounting itself remains correct.

**Minimal surgical fix**

Record a per-request `base_available_to_g2` flag from the actual reader inputs, including any successfully injected cached BASE. Compute the ungrounded-DO metric from that flag. Continue reporting carried G1 evidence independently.

---

### P1-02 — Streaming eviction can receive full evidence-page recall after discarding every answer token

**Locations**

- `runtime.py:563–574`
- `run_t7.py:643–645`
- `run_t7.py:270–272`
- `run_t7.py:145–160`

**Severity:** P1 — Misleading cross-method retrieval diagnostic.

The heavy-hitter implementation evicts individual tokens. The serving evaluator subsequently converts surviving token indices into page IDs:

```python
observed = {
    i // 64 for i in reader.layout.physical_token_indices
}
```

Retaining any single token from a page earns the same page-recall credit as retaining the full page.

#### Reproduction

Using the production serving factory and evaluator:

```text
--stage 3.4_serving
--model-path tiny
--device cpu
--suite r6_evicted
--eval-lens 4099
--eval-pairs 1
--seed 401
```

For the first generated case:

| Quantity | Observed |
|---|---|
| Gold page | 25 |
| Gold answer | `2527` |
| Answer-bearing token positions | 1606–1609 |
| Surviving positions on gold page | 1600, 1601, 1602 |
| Surviving answer tokens | 0 |
| `gold_page_recall_late` | `1.0` |

The page was touched, but its answer-bearing content was completely evicted.

**Impact:** Retrieval-quality comparisons between token-level eviction and whole-page retrieval can be misleading. The generated answer and exact-answer score are still evaluated normally.

**Minimal surgical fix**

Report separate measures for:

- Pages containing at least one retained token.
- Fully retained pages.
- Retained evidence spans or answer-bearing tokens.

Perform evidence-span joins exclusively after inference using evaluator-owned metadata.

---

### P1-03 — Physical remote/tail activation interventions are absent from the Track 7 runner

**Locations**

- `replay.py:343–368`
- `replay.py:372–407`
- `run_t7.py:353–360`
- `run_t7.py:377–387`
- `run_t7.py:548–566`

**Severity:** P1 — Experiment integration gap.

`swap_remote_tail_kv()` implements all four physical-frame combinations correctly. The tail-only and exact initial-prefix reuse helpers are also implemented.

However, the real runner's variant construction only schedules:

- The six crossed policies.
- Optional G64 policies.
- A, C and two suffix boundaries for the replay stage.
- The four separate geometry diagnostic variants.

Neither `stage_crossed()` nor `stage_replay()` invokes `swap_remote_tail_kv()`.

**Impact:** Current runner outputs cannot establish whether the R6 reconstruction gain originates in selected remote KV, tail KV, or their interaction. They also cannot establish the dispatch's condition for proceeding to tail-only replay.

**Minimal surgical fix**

Add an explicit R6 activation-intervention mode that:

1. Freezes the same original route.
2. Constructs physical A and physical C once.
3. Derives disjoint remote and tail masks over the packed survivors.
4. Executes all four swap combinations with fresh online decode buffers.
5. Records the intervention sources and shared route hashes.

Retain the existing six-policy crossed experiment unchanged.

The underlying mechanism works. No existing output falsely labels a swap experiment as executed, which keeps this finding below P0.

---

### P1-04 — Evicted R6 serving currently exercises only the stateless control

**Locations**

- `run_t7.py:142–143`
- `run_t7.py:199–206`
- `run_t7.py:596–619`
- `runtime.py:81–99,119–123`

**Severity:** P1 — Missing positive-control integration.

`RawArchiveStore` supports an `authorized_state` field, but `Case.archive()` does not supply one. The serving router receives only the public question, index and eligible pages.

The evicted R6 cohort is explicitly labeled:

```python
audit["directive_state"] = "stateless_control"
```

That label accurately describes the implementation.

The Wave 3 dispatch additionally requires a causal state ingested while the directive remains visible, followed by directive eviction and a state-swap control.

**Impact:** Current evicted R6 serving results can establish stateless-control behavior. They cannot establish the proposed causal state mechanism or demonstrate state-dependent route switching.

**Minimal surgical fix**

Implement a separate, explicitly identified stateful serving arm:

- Capture authorized information during causal ingestion.
- Evict the original directive before routing and reconstruction.
- Account for state storage.
- Compare native, swapped and missing states on matched worlds.
- Assert the same visible-token inputs across the state interventions.

I found no evidence of direct gold injection into the existing stateless serving router.

---

## 4. P2 findings

### P2-01 — Shuffled-K control stratifies by requested length instead of realized prefix length

**Locations**

- `budget.py:241–257`
- `run_t7.py:130–139,222–240`
- `run_t7.py:498–503`

`shuffled_budget_control()` correctly preserves the histogram for each supplied length.

The runner supplies:

```python
[c.length for c in cases]
```

Here `c.length` is the requested cohort budget. All cases within that runner cohort receive the same value.

An existing real benchmark artifact,

`workflow/03_meis_v4/results_wave2/t2a_fourcell_1p5b_nolima_cap16/result.json`,

contains 100 cases with 15 different realized prefix lengths ranging from 16,163 to 16,189 under the same 16,384-token budget.

Thus, the current implementation guarantees the requested-budget histogram. It does not guarantee the exact realized-length histogram.

I could not establish an actual changed adaptive-K assignment on the unavailable raw public cohort, so this remains P2.

**Minimal fix**

Use `len(c.ids)` as the stratum and verify:

```python
Counter(zip(lengths, ks)) == Counter(zip(lengths, shuffled))
```

Alternatively, explicitly identify nominal token-budget strata in the experiment definition if that is the intended control.

---

### P2-02 — Serving and replay use different FP32 RoPE rephasing calculations

**Locations**

- `layout.py:187–209`
- `replay.py:237–249`
- `runtime.py:201–205,385,407,517–518`
- `hegelkv/v4/track2_recompress.py:52–61`

Replay composes the absolute write and read cosine/sine tables. Serving computes a direct phase shift from `(new_position - old_position) * inv_freq`.

These are mathematically equivalent for fixed, unit-scaled Qwen2.5 RoPE. They can differ numerically because the absolute angles undergo different FP32 rounding.

On a generated 16K R6 retained example using a real HuggingFace Qwen2 implementation with 128-dimensional attention heads:

| Measurement | Observed difference |
|---|---:|
| Maximum absolute FP32 K difference | `4.4101e-4` |
| V difference | `0` |
| Maximum question-logit difference | `7.15e-7` |

The serving shortcut also lacks the explicit nonunit-table normalization supported by `layout.py`.

**Minimal fix**

Share the model-derived FP32 write/read table composition between replay and serving. Compute the relative table once per frame and reuse it across layers.

I found no demonstrated wrong answer from this difference on the tested fixed-frequency configurations.

---

### P2-03 — Optional R3 reporting retains an empty-population private accuracy

**Locations**

- `run_t8a_shadow.py:162–169`
- `hegelkv/train_eval.py:532–533,785–792`

The R3 runner explicitly sets:

```python
metrics["pg_hit_rate"] = None
```

because compact R3 contains no private queries. The inherited evaluator still emits `private_accuracy = 0.0` for its empty private-query subset.

A real compact R3 shadow evaluation produced public and overall accuracy of `1/6`, with private accuracy reported as zero despite no private queries.

This is an ancillary field inherited from the shared evaluator. It does not enter the requested R3 branch or primary R4 comparisons.

**Minimal fix**

Set `metrics["private_accuracy"] = None` in the existing R3-specific block. Leave the protected shared evaluator unchanged.

---

### P2-04 — CPU peak-memory values are process-wide high-water marks

**Locations**

- `runtime.py:709–710`
- `run_t7.py:254–258,683–684`

The CPU peak measurement uses:

```python
resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
```

That quantity represents the process lifetime's maximum resident memory. Later serving arms inherit the high-water mark created by earlier arms, even after their allocations have been released.

The randomized execution order does not remove this attribution problem.

**Minimal fix**

Rename the field to `process_peak_cpu_mb` or collect isolated per-arm peak measurements using a worker process or appropriately sampled resident-memory measurements.

GPU peak allocation is separately reset at the beginning of each measured trial.

---

## 5. Contracts, geometry and replay

### 5.1 Gap semantics and position bounds — PASS

**References:** `contracts.py:57–116`, `layout.py:30–52,75–92`, `runtime.py:67–75,152–184`.

The implementation correctly initializes both predecessor coordinates to `-1` and appends `next_position` to the survivor traversal.

For consecutive physical positions \(p_{i-1},p_i\),

\[
g_i=p_i-p_{i-1}-1
\]

and

\[
p_i^r=p_{i-1}^r+1+\min(g_i,\delta).
\]

The resulting semantics are correct.

| Condition | Result |
|---|---|
| Virtual predecessor `-1` | PASS |
| Leading omitted tokens | PASS |
| Internal omitted gaps | PASS |
| Final gap to `next_position` | PASS |
| `gap_cap=None` recovers physical coordinates | PASS |
| `gap_cap=0` produces contiguous coordinates | PASS |
| Sink, remote and tail deduplication | PASS |
| Excluded tail pages removed | PASS |
| Oversized survivor-plus-online reservation rejected | PASS |

For example, survivor indices `[4, 5, 12]`, next position `20` and cap `2` produce survivor positions `[2, 3, 6]` and query start `9`.

The safe cap implements:

\[
\delta_{\mathrm{safe}}=
\min\left(64,\left\lfloor
\frac{32768-N-Q}{m}
\right\rfloor\right).
\]

When \(m=0\), it returns the hard cap directly. Negative available capacity is rejected.

Production serving additionally clamps the accepted limit against the model configuration and 32,768.

### 5.2 FP32 rephasing and donor immutability — PASS

**References:** `layout.py:169–172,195–236,265–272`, `replay.py:73–87,177–210,230–256`.

The half-rotation convention is:

```python
left, right = x.chunk(2, dim=-1)
torch.cat((-right, left), -1)
```

This matches HuggingFace Qwen2.

For standard unit-scale RoPE, the composition implements:

\[
K^{w\rightarrow r}
=R(p^r)R(p^w)^TK^w.
\]

The implementation additionally inverts the actual write table using its determinant when nonunit scaling is present.

Verified properties:

- Relative rotation formed in FP32.
- Rephasing applied once to the packed KV-head representation.
- Final dtype conversion occurs after rotation.
- V remains unchanged.
- `index_select` constructs gathered donor tensors independently.
- No in-place donor KV or stored residual modification was found.
- Pre-RoPE capture supports direct rotation into read coordinates.

The separate serving-rounding difference is documented in P2-02.

### 5.3 Layer-boundary semantics — PASS

**References:** `replay.py:108–151,177–206,214–256`.

| Boundary | Expected behavior | Result |
|---|---|---|
| `b=0` | Rebuild from surviving token IDs | PASS |
| `0<b<L` | Retain original KV below boundary | PASS |
| Layer `b` | Project gathered original \(H_b\) | PASS |
| Layer `b+1` | First context-changed KV | PASS |
| `b=L` with physical reading | Recover A | PASS |
| Full C after dropped-token mutation | Strictly invariant | PASS |

The `b+1` result follows directly from projecting K and V before the attention update of block `b`.

A compact read frame intentionally rephases reused lower KV. Consequently, the `b=L` identity with A applies to physical reading.

The runner selects the intended suffix boundaries:

- 28 layers → `14`, `21`.
- 36 layers → `18`, `27`.

### 5.4 Physical remote/tail swaps — PASS at module level

**Reference:** `replay.py:343–368`.

The implementation verifies physical coordinates, compatible caches, identical read frames and disjoint masks.

All four combinations are produced:

| Remote source | Tail source |
|---|---|
| Original | Original |
| Original | C |
| C | Original |
| C | C |

Both K and V are selected from the corresponding source. The unmasked sink remains original.

Runner integration remains open under P1-03.

---

## 6. Router redesign

### 6.1 R0 device-resident voting — PASS

**References:** `vote.py:35–85,126–146,170–188`, `run_t7.py:278–286,467–476`.

The hot voting path:

1. Sorts the short per-slot candidate dimension.
2. Removes duplicate votes within each slot.
3. Masks invalid and ineligible physical pages.
4. Accumulates a device-side `int32` histogram using `scatter_add_`.
5. Ranks using the unique integer key

\[
\operatorname{key}(p)=
\operatorname{votes}(p)(N+1)-p.
\]

This ranking deterministically resolves equal counts in favor of the lower physical page ID.

Dense-layer abstention is preserved through empty proposal rows and optional slot masks.

| Requirement | Result |
|---|---|
| Device-side integer histogram | PASS |
| No Python `Counter` during R0 aggregation | PASS |
| No `.tolist()` during R0 aggregation | PASS |
| No R0 vocabulary projection | PASS |
| Unique vote per slot/page | PASS |
| Earlier-page deterministic ties | PASS |
| Dense-layer abstention | PASS |
| Legacy ranked-page and validity-mask parity | PASS on exercised cases |

The compact final route manifest is copied to the CPU using `.cpu().numpy()`. This is a bounded output transfer.

The Python `Counter` and `.tolist()` in `run_t7.py:283` belong to the explicit legacy reference implementation. The runner compares the two routes and raises on disagreement.

Actual CUDA histogram execution remains unverified.

### 6.2 R1 semantic scout — PASS

**References:** `scout.py:21–47,50–95,121–178,217–274`, `run_t7.py:407–416`.

The scout uses:

- Detached shared token embeddings.
- Public question tokens.
- Public archive token IDs.
- An eligibility mask.
- A learned 64-dimensional projection.
- A separate unigram-overlap channel.

The reader embedding weights are neither updated nor registered as trainable scout parameters.

#### Exact storage accounting at 256K

For 262,144 tokens:

\[
4096\text{ pages}\times4\text{ spans}
\times64\text{ dimensions}\times2\text{ bytes}
=2,097,152\text{ bytes}.
\]

The actual long-archive evaluation measured:

| Storage | Bytes |
|---|---:|
| Raw int32 archive IDs | 1,048,576 |
| BF16 semantic directory | 2,097,152 |
| Unigram postings for the exercised archive | 1,045,768 |

The directory is exactly **2 MiB**. Postings are an additional, separately reported cost.

#### Split isolation

For the production 2,688-scene construction:

| Split | Scenes | Entity families | Template IDs |
|---|---:|---|---|
| Train | 2048 | 16–47 | 112–115 |
| Development | 384 | 48–79 | 116–119 |
| Validation | 256 | 80–111 | 120–123 |

Document seeds use `seed + 3*i + split`, giving disjoint streams within each dataset construction.

Neighbor expansion deduplicates candidates before truncation and consumes the same K budget as directly proposed pages.

### 6.3 R2 adaptive budget — PASS with P2-01 qualification

**References:** `budget.py:61–107,138–156,208–257`, `run_t7.py:427–455,491–503`.

The inference feature interface uses a finite allowlist. Arbitrary keys are rejected, including metadata associated with:

- Gold labels.
- Recall.
- Evidence.
- Benchmarks and suites.
- Worlds.
- Correctness.

The controller receives routing statistics. Actual answer outcomes enter the supervised development calibration separately.

A single greedy ranking supplies the three budget prefixes, establishing:

\[
S_8\subseteq S_{16}\subseteq S_{32}.
\]

The redundancy penalty is active. The cost-aware chooser resolves equal utilities toward smaller budgets.

The shuffled-K falsifier is implemented and preserves histograms for its supplied strata. The runner's nominal-versus-realized length distinction is P2-01.

---

## 7. Serving runtime and Track 7 runner

### 7.1 Raw archive and warm cache — PASS

**References:** `runtime.py:78–132,245–286,288–371`, `contracts.py:326–336`.

The raw archive stores contiguous CPU `int32` IDs.

\[
262144\times4=1,048,576\text{ bytes}=1\text{ MiB}.
\]

Visibility masks are applied before public indexing and reconstruction. Invisible token positions receive redacted values in the aligned public representation.

The warm cache identity incorporates model identity, prefix version, survivor selection, write/read layouts and layer boundary. Cache tables are separated by layer.

Verified behavior includes:

- Version isolation.
- Rejection of stale archive access.
- Deduplicated physical page requests.
- Coalescing contiguous cache misses.
- Correct restoration of requested order.
- Distinct storage for lower KV and boundary residuals.
- Exact layer-zero pre-RoPE reuse for the default warm path.

The CUDA implementation uses a transfer stream, compute-stream waits and `record_stream`. Actual pinned-memory DMA and overlap could not be measured here.

### 7.2 Chronological blind KU packing — PASS

**Reference:** `runtime.py:584–649`.

The packing decision uses dates, session roles and conversation content. It proceeds oldest-first up to the prefix cap.

Evidence annotations, answer-session IDs and gold answers are consulted after the prefix and question have been constructed.

The audit found no evidence-driven:

- Session selection.
- Prefix extension.
- Gap filling.
- Question removal.
- Query alteration.

Lost evidence is logged independently.

The earlier reader experiments retain their explicitly identified legacy evidence-preserving KU packing. The serving path uses the chronological blind pack.

### 7.3 Real sibling integration and crossed-route freezing — PASS

**References:** `run_t7.py:41–53,289–296,324–341,353–387`.

The runner imports the actual Wave 3 sibling implementations. Missing siblings raise an import error. No fake runner fallback was found in real stages.

The route is serialized and reconstructed once before the intervention loop. Survivor indices are also constructed before that loop.

The exercised crossed run produced 24 rows, comprising four R6 example/control instances and six interventions each. The route and survivor identities remained fixed within each instance.

| Policy | Prefix source | Read frame |
|---|---|---|
| A | Original donor | Physical |
| B_static | Original donor | Compact |
| C | Physical rebuild | Physical |
| D | Compact rebuild | Compact |
| X | Physical rebuild | Compact |
| Y | Compact rebuild | Physical |

R6 oracle-page injection is explicitly confined to the reader diagnostic. Public selectors use the actual question-driven selection paths.

### 7.4 Native full KV and failure retention — PASS

**References:** `runtime.py:489–496,665–670,713–755`, `run_t7.py:222–239,654–732`.

`native_full_kv()` rejects an oversized physical context before constructing the reader. It does not silently crop the prefix.

The 32K generation path reserves space when constructing the benchmark item. In the exercised evicted R6 case, the generated prefix contained 32,640 tokens and native reconstruction retained all 32,576 visible tokens after the one excluded 64-token page was removed.

The serving benchmark retains errors at the following levels:

- Model loading.
- Scout setup.
- Cohort construction.
- Warmups.
- Timed trials.
- Natural-stop quality execution.

Failed trials remain represented in failure lists and status summaries. Partial execution produces an explicit partial report.

#### Long-archive execution

Using the production serving factory, generated R6-Evicted archives and tiny HF Qwen2:

| Archive length | Raw | Warm `b=0` | Contiguous | Native | B-static |
|---:|---|---|---|---|---|
| 65,536 | PASS | PASS | PASS | Unsupported | Unsupported |
| 131,072 | PASS | PASS | PASS | Unsupported | Unsupported |
| 262,144 | PASS | PASS | PASS | Unsupported | Unsupported |

Raw and warm paths produced identical 32-token outputs on these exercised cases. The observed maximum absolute coordinates were 2,682, 2,746 and 2,746 respectively.

The full long-length heavy-hitter sweep was not executed.

The serving benchmark measures the first query against each freshly ingested archive. Its `Q=8` and `Q=32` amortizations are analytical ingestion-cost amortizations. These results alone do not establish empirical repeated-query cache-hit rates.

---

## 8. Explicit Qwen2.5 GPU runtime compatibility audit

### 8.1 Target model configurations

The published model configurations establish the following expected geometry.

| Property | Qwen2.5-1.5B-Instruct | Qwen2.5-3B-Instruct |
|---|---:|---:|
| Decoder layers | 28 | 36 |
| Hidden dimension | 1536 | 2048 |
| Query heads | 12 | 16 |
| KV heads | 2 | 2 |
| Head dimension | 128 | 128 |
| GQA repetition factor | 6 | 8 |
| Maximum positions | 32768 | 32768 |
| Sliding-window attention enabled | No | No |

Sources: [Qwen2.5-1.5B configuration](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/config.json) and [Qwen2.5-3B configuration](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/config.json).

### 8.2 Compatibility matrix

| Hazard | Relevant source | Assessment |
|---|---|---|
| `DynamicCache` mutation | `vote.py:148–162` | PASS on installed Transformers |
| Legacy `past_key_values` assumptions | `replay.py:108–151`, `runtime.py:411–448` | PASS for production packed path |
| Decoder-level `rotary_emb` | `replay.py:73–83`, `run_t7.py:306`, `runtime.py:320,391` | PASS on installed Transformers, version-sensitive |
| `rotary_emb.inv_freq` | `runtime.py:201–205` | PASS for standard fixed Qwen RoPE |
| `position_ids` shape and dtype | `replay.py:77–83`, `runtime.py:387–391` | PASS |
| Prefix causal masking | `replay.py:90–105` | PASS |
| Appended question masking | `runtime.py:432–448` | PASS |
| Single-token decode visibility | `runtime.py:438–448` | PASS |
| `head_dim` access | `replay.py:120–128`, `runtime.py:304,329,398` | PASS on installed Transformers |
| GQA grouping | `replay.py:97–105`, `runtime.py:448` | Both target shapes exercised on CPU |
| BF16 rotation and casts | `layout.py:169–172,222–236` | PASS with numerical qualification |
| Sliding-window handling | `replay.py:121–122` | Compatible with published target configurations |
| GPU SDPA kernel selection | `replay.py:102–105`, `runtime.py:448` | Requires CUDA validation |
| Triton single-query backend | `runtime.py:438–444` | Requires CUDA validation |
| Pinned-memory overlap | `runtime.py:340–363` | Requires CUDA validation |

### 8.3 DynamicCache and `past_key_values`

The main packed execution path does not depend on HuggingFace's evolving cache-return structure.

Replay directly projects the decoder layers and manages explicit KV tuples. The production packed reader allocates private online KV buffers for each decode.

The independent decoder helper in `vote.py` shallow-copies the `DynamicCache` container and individual cache layers before invoking a decoder that might append to them.

The exercised HuggingFace cache retained its original sequence length of 129 tokens after the helper call.

I found no production dependency on blindly unpacking a modern cache as an obsolete tuple-of-tuples return value.

### 8.4 Attention masks and position IDs

`replay.py:90–105` correctly distinguishes:

- Full causal prefix attention.
- Appended multi-token queries requiring a lower-right causal triangle.
- Single-token queries that can see every existing key.

`runtime.py:445–448` builds the corresponding Boolean mask using `tril_(first)`, where `first` is the number of already cached tokens.

The direction agrees with PyTorch SDPA's Boolean mask convention. Its GQA implementation requires query-head divisibility by KV-head count, which both target configurations satisfy. See the [PyTorch 2.8 SDPA specification](https://docs.pytorch.org/docs/2.8/generated/torch.nn.functional.scaled_dot_product_attention.html).

Explicit position IDs use integer tensors and preserve the selected read frame during question processing and generation.

### 8.5 Real HF architecture and numerical parity experiment

I instantiated actual HuggingFace Qwen2 decoder implementations with random weights, three decoder layers, the published 128-dimensional heads, both target GQA ratios and standard Qwen2.5 RoPE frequency.

The comparison included physical, rebuilt physical and rebuilt compact configurations.

| Measurement | Result |
|---|---:|
| Maximum FP32 logit error against eager reference | `5.54e-6` |
| FP32 greedy parity across exercised configurations | PASS |
| Maximum observed BF16 logit difference | `0.0419921875` |
| BF16 greedy discrepancies | One near-tie |
| Raw versus warm `b=0` KV parity | PASS |
| Legacy versus R0 route parity | PASS |

For the BF16 discrepancy, the 16-query-head physical rebuild produced different third generated tokens between the replay decoder and the production packed reader. The packed reader's top two logits were both `2.84375`. The replay computation produced `2.859375` and `2.84375`.

This is consistent with BF16 rounding and differences between CPU grouped-attention execution paths. The FP32 results and position/mask checks provide no evidence of a frame error.

### 8.6 Remaining GPU hazards

**Transformers version compatibility**

The implementation assumes a decoder-level rotary embedding accepting `(x, position_ids)`, per-attention `head_dim`, and a compatible checkpoint-loading API.

These assumptions hold on the installed version. Older implementations such as [Transformers 4.43.1 Qwen2](https://github.com/huggingface/transformers/blob/v4.43.1/src/transformers/models/qwen2/modeling_qwen2.py#L193-L225) use an attention-local rotary implementation with a different calling convention.

The current runner has no explicit compatibility preflight for these attributes.

**CUDA GQA and memory pressure**

The CUDA replay path passes `enable_gqa=True` directly to SDPA. The supported FlashAttention or math backend must handle the given dtype, dimensions and masks. A fallback to memory-intensive attention at native context lengths creates an OOM risk, particularly during original-donor construction.

**BF16 capability**

The default runner dtype is BF16. A production launch should establish BF16 support for the selected CUDA device before loading and executing the model.

**Recommended surgical hardening**

Add a compatibility preflight in `run_t7.Job.__init__()` that verifies:

- Supported PyTorch and Transformers APIs.
- Decoder-level rotary embedding and required frequency attributes.
- Full-attention Qwen2 layers.
- Query-head divisibility by KV-head count.
- Expected projection dimensions.
- BF16 support on the actual selected CUDA device.
- A short grouped-attention prefill and appended-question decode.

This can be implemented entirely within Wave 3.

**GPU conclusion:** No definite Qwen2.5 production crash was established on the available implementation. Full pretrained CUDA execution, GPU SDPA dispatch, Triton decode and asynchronous pinned transfers remain unverified. These unexecuted paths are not classified as P0 based on speculation.

---

## 9. Track 8A — Shadow Portal

**Overall result: PASS for the requested core mechanism.**

**References:** `shadow_portal.py:31–53,118–170,208–234,294–317,325–333`, `run_t8a_shadow.py:82–112,143–169`.

### 9.1 Forward identity and surrogate gradient

The implementation computes:

\[
u(S)=\sum_i\operatorname{softmax}(s_S)_i
\operatorname{sg}(F_i)
\]

\[
d=u(V\cup E)-u(V)
\]

\[
h_{\mathrm{new}}=h_{\mathrm{vertical}}
+\lambda(d-\operatorname{sg}(d)).
\]

The increment is exactly zero in the forward pass for finite values, while retaining the intended gradient.

The null mode detaches the entire increment.

| Check | Result |
|---|---|
| Fixed-weight forward-logit parity with V | PASS |
| Active shadow gradient contribution | PASS |
| Null gradient parity | PASS |
| Candidate features detached in auxiliary path | PASS |
| Existing vertical straight-through contribution retained | PASS |
| Rows without legal edges skipped | PASS |

### 9.2 Hard-hop isolation

`_ShadowViews.allocate()` obtains the hard choice from the ordinary vertical allocator before constructing the surrogate correction.

The shadow portal is enabled only during training. Evaluation bypasses shadow edge generation.

CPU integration exercised all eight arms, including the physical bridge. Shadow proposals were observed during training, with zero hard shadow hops. Evaluation produced no shadow proposals.

The physical `mixed_H` bridge remains a separate intentional hard-portal experiment.

### 9.3 Public causal slate and sham

The index is built from the cut-specific public node bank and visibility masks. Destination features come from public keys.

The slate excludes visited nodes and illegal destinations. Sham permutation preserves archive and depth eligibility, with degeneracies explicitly counted.

I found no donor-private-byte read in the shadow mechanism.

### 9.4 Live chart balancing

`shadow_portal.py:50–53,308–316` computes:

\[
0.01\sum_{i=1}^{4}\bar{\pi}_i
\log(4\bar{\pi}_i).
\]

The live chart probabilities enter the loss before detachment. Detachment is applied to the subsequent telemetry.

This is the requested differentiable KL balance mechanism.

### 9.5 Seeds and stripped export

Training and evaluation use independent seed arguments and separate sample-generation streams.

`export_stripped_vertical()` constructs a fresh vertical executor, removes shadow-specific state and freezes the exported model.

The optional R3 empty-population reporting issue is recorded as P2-03.

---

## 10. Track 8B — Joint-Address Residual Bloom

**Overall result: Core mechanisms pass. P0-01 and P1-01 remain open.**

### 10.1 Redacted public-header parsing — PASS

**References:** `joint_bloom.py:78–123,137–152,260–279`.

The parser selects complete, visible pages before extracting fields.

It reads prescribed framing tokens, public entity/relation fields and record-type markers. It does not scan arbitrary payload contents for matching addresses.

Verified invariances include:

- Hidden or invisible pages.
- Value payloads.
- Detail nibbles.
- Incomplete records.
- Future-cut content.
- Preference changes.

Ancestor aggregation applies visibility masking. Deletion rebuilds affected OR levels from the remaining leaves.

### 10.2 Sketch representation — PASS

**References:** `joint_bloom.py:126–152,168–275`.

| Representation | Inference storage per node |
|---|---:|
| Exact1024 | 128 bytes |
| T256 | 32 bytes |
| H256 | 32 bytes |
| U | 32 bytes |
| J | 32 bytes |

`Exact1024` uses the public joint address:

\[
16e+r.
\]

The packed 256-bit sketches occupy 32 actual bytes per node during inference.

The learned residual paths retain their differentiable training representations and pack hard bits during inference.

### 10.3 Crossed-pair negatives — PASS

**References:** `joint_bloom.py:168–187,281–297`.

The membership construction includes wrong-relation and crossed-pair examples.

The crossed negative constructs a missing joint address from two individually supported components:

\[
(e,r')+(e',r)\rightarrow (e,r).
\]

Membership supervision is derived from public header membership. The loss is active with the requested coefficient of `0.1`.

### 10.4 Conditional preference-weighted allocation — PASS

**References:** `joint_bloom.py:317–330,333–436,479–522`.

The allocator enumerates:

\[
1+4+\binom42=11
\]

possible empty, singleton and two-page sets.

It applies:

- Physical page distinctness.
- Resource feasibility.
- Actual per-goal attachment availability.
- Cached BASE dependencies.
- Local override availability.
- Predicted marginal utility.
- Current preference weights.

No mandatory detail reservation was found in the conditional allocator.

Counterfactual role labels are joined through the training-only loss. Evaluation uses predicted utility and public candidate information.

### 10.5 Exact 105-pair dH15 reducer — PASS

**References:** `joint_bloom.py:26–75`, `run_t8b_joint.py:125–174`.

The reducer computes:

\[
dH_{15}
=
HV(P_{15})-
\max_{0\le i<j<15}
HV(\{P_i,P_j\}).
\]

It explicitly enumerates:

\[
\binom{15}{2}=105
\]

pairs.

The first-seven `delta_H` comparison remains separate.

The scene bootstrap retains both worlds, both cuts, all fifteen preferences and all three goals. It recomputes the optimal pair in each bootstrap draw.

The preference evaluation constructs one shared archive and resets mutable read state between preferences.

### 10.6 Physical payments and carried evidence — PARTIAL

**Reference:** `joint_bloom.py:608–643`.

Physical debits are recovered from pre-remap valid, chosen, positive-cost leaf actions.

The audit checks both the two-page cap and aggregate agreement with actual fetched-page telemetry.

Carried attachments are counted separately from newly paid pages.

The remaining issue concerns the interpretation of whether a carried BASE is operationally available to a fresh G2 read, as demonstrated in P1-01.

---

## 11. Track 8C — Bounded probes

**Overall result: PASS.**

### 11.1 TwoStoredReflector

**References:** `probes_t5_t6.py:30–45,48–87`.

The implementation:

1. Redacts positions at and beyond `query_at`.
2. Runs the causal admission mechanism.
3. Excludes nonadmitted events.
4. Preserves chronological order within each subject.
5. Selects the latest two observed changed bindings.
6. Constructs the reflector from the corresponding value differences.

The correction is:

\[
-2qD(D^TD)^\dagger D^T.
\]

The original causal binding channel remains present.

Since \(D\) contains at most two columns,

\[
\operatorname{rank}
\left(D(D^TD)^\dagger D^T\right)\le2.
\]

Empty and dependent directions are handled through the Gram-matrix pseudoinverse.

No gold rebind labels or future event values enter the reflector construction.

### 11.2 Independent H4 orthogonal initialization

**Reference:** `probes_t5_t6.py:90–117`.

The random orthogonal arm initializes separate matrices for:

- `W_K`
- `W_V`
- `W_Q`
- `P_Q`

Each of four heads receives its own generator seed for each projection family, giving sixteen distinct initialization streams.

The random-gain draw is shared between the two random-gain arms. The independent-map arm therefore changes the intended geometry while preserving the gain comparison.

The initialization avoids applying a common orthogonal change of basis that would cancel in the transport computation.

### 11.3 T6 identical frozen gates

**References:** `probes_t5_t6.py:192–209,221–260`, `run_t8c_probes.py:122–141`.

The `0.15` baseline captures the actual trigger outputs. The `1.0` treatment reuses the captured frames without rerunning the classifier against the intervened slow-memory state.

The captured tape includes:

- Shell gates.
- Raw trigger score.
- Pending state.
- Waiting state.
- Match state.

The implementation explicitly checks every corresponding stacked tensor using `torch.equal`.

The persistence-off arm recomputes its trigger as required.

The fast-gain path remains unchanged. A native checkpoint smoke experiment and the automated probe tests exercised the gain interventions successfully.

---

## 12. Test evidence and release recommendation

### Automated suite

The complete Wave 3 suite was executed with repository-writing features disabled.

```text
150 passed in 28.27s
```

Additional Track 7 production-path smoke executions produced:

| Stage | Rows | Result |
|---|---:|---|
| `3.1_crossed` | 24 | PASS |
| `3.1_diag256` | 1024 | PASS |
| `3.2_replay` | 16 | PASS |
| `3.2_router` | 22 | PASS |
| `3.4_serving` | 12 | PASS |

These executions establish CPU integration and control-flow correctness for the exercised configurations. They do not establish pretrained-model accuracy or GPU performance.

### Required disposition

| Priority | Finding | Disposition |
|---|---|---|
| P0-01 | Undefined subtree FPR reported as zero | **Fix before scientific sign-off** |
| P1-01 | Cached BASE grounding overstatement | Fix before allocator interpretation |
| P1-02 | Token eviction earns full page-recall credit | Fix before cross-method recall comparisons |
| P1-03 | Physical swap interventions absent from runner | Complete before activation attribution |
| P1-04 | Stateful evicted R6 positive control absent | Complete before causal serving claims |
| P2-01 | Nominal-length shuffled-K strata | Clarify or tighten |
| P2-02 | Different FP32 rephasing calculations | Unify for numerical consistency |
| P2-03 | Empty private R3 accuracy | Emit null |
| P2-04 | Process-wide CPU peak attribution | Relabel or isolate measurement |

**Final disposition:** Wave 3 has one demonstrated blocking scientific reporting defect. The protected boundary is intact, the complete automated suite passes, and the principal geometry, routing, shadow-gradient, Bloom-reduction and bounded-probe mechanisms are active on the exercised paths.

The immediate P0 repair is localized to `run_t8b_joint.py:180` and its regression test. No protected-file change is necessary.

**Repository files written during this audit: zero.**