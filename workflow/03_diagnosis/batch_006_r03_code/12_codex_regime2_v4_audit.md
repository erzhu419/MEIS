# Verdict — **FAIL**

**P0: 1 · P1: 3 · P2: 2**

Independently audited `84350cf..52c4ebc` on `meis-v2-concentric-kv`, including both implementation commits and the intervening documentation commit.

**297 tests passed · 3 CUDA tests skipped.** All audit probes were read-only. No repository files were modified.

## 1. Findings

| Severity | Finding | Evidence |
|---|---|---|
| **P0** | **Direct pilot can still return `verified=False` with `GO`.** | [`stage0a_runner.py:574–575`](remapkv/regime2/stage0a_runner.py#L574-L575), [601–611](remapkv/regime2/stage0a_runner.py#L601-L611), [792–796](remapkv/regime2/stage0a_runner.py#L792-L796). Frozen arms bypass immutability validation. Reproduced with 36 synthetic pilot rows and one failed `sparse_frozen` cache check. Direct execution returned `False, GO`. Merging the identical payload returned `False, INVALID`. |
| **P1** | **Benchmark shortcuts recover 100% paired accuracy.** | [`stage0a_benchmark.py:73–115`](remapkv/regime2/stage0a_benchmark.py#L73-L115), [243–256](remapkv/regime2/stage0a_benchmark.py#L243-L256). Directive punctuation, length and archive placement expose the correct slot. Detailed results below. |
| **P1** | **BF16 gathered attention is numerically lossy.** | [`rope_adapter.py:204–214`](remapkv/regime2/rope_adapter.py#L204-L214), [227–255](remapkv/regime2/rope_adapter.py#L227-L255). BF16 rounding changes selected pages. Separate AV accumulation independently exceeds the declared `0.01` tolerance. |
| **P1** | **Contradictory verification evidence can produce `GO`.** | [`stage0a_runner.py:472–484`](remapkv/regime2/stage0a_runner.py#L472-L484), [843–848](remapkv/regime2/stage0a_runner.py#L843-L848). Unequal before/after SHA-256 values, `stripped_exact=1.0` against a `.01` limit, and Step-0 errors exceeding tolerance each independently produced `verified=True, GO` when passing flags were retained. |
| **P2** | **Ambiguous duplicate JSON keys are accepted.** | [`stage0a_runner.py:812–818`](remapkv/regime2/stage0a_runner.py#L812-L818). A shard containing `"verified": false, "verified": true` returned `GO` through Python's last-key-wins parsing. |
| **P2** | **FLOP accounting no longer represents actual optimized execution.** | [`rope_adapter.py:394–404`](remapkv/regime2/rope_adapter.py#L394-L404), [433–446](remapkv/regime2/rope_adapter.py#L433-L446). The profile still charges full AV multiplication and every Cholesky factorization despite gathered AV and conditional factor reuse. Nominal parity remains intact. |

The direct-pilot P0 is a pre-existing vulnerability that survives the v3/v4 changes.

## 2. Previous audit closure

I independently replayed the original failure cases using 24 synthetic single-arm shards.

| Adversarial case | Observed decision | Result |
|---|---|---|
| Failed `sparse_headroom_ok` | `DIAGNOSTICALLY_INADEQUATE` | PASS |
| Failed `oracle_competent` | `DIAGNOSTICALLY_INADEQUATE` | PASS |
| Empty `verification=[]` | `INVALID` | PASS |
| Uniform four-layer settings | `INVALID` | PASS |
| Missing required shard metadata | `INVALID` | PASS |
| Malformed JSON | `INVALID` | PASS |
| `verified=False` with otherwise passing rows | `INVALID` | PASS |
| Insufficient trained KV checks | `INVALID` | PASS |
| Contradictory unrelated degradation | `INVALID` | PASS |
| Violated Fréchet upper/lower bounds | `INVALID` | PASS |

Relevant implementation: [`stage0a_runner.py:424–515`](remapkv/regime2/stage0a_runner.py#L424-L515), [552–630](remapkv/regime2/stage0a_runner.py#L552-L630), [799–850](remapkv/regime2/stage0a_runner.py#L799-L850).

Two intentional qualifications remain.

- KV coverage uses minimum counts. Both `8193` and `4097` are accepted.
- Fréchet validation applies whenever either marginal is supplied. Omitting both `control_exact` and `revision_exact` still permits `GO`, explicitly tested at [`test_regime2_stage0.py:1391–1404`](remapkv/tests/test_regime2_stage0.py#L1391-L1404).

**The original `09` merge and arithmetic defects are closed under their specified acceptance criteria.** The additional bypasses above prevent broader fail-closed certification.

## 3. Benchmark integrity

### Structural integrity — PASS

Using the [official Qwen2.5 tokenizer](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/tokenizer.json), the audit covered **1,536 pairs and 36,864 archive records**, with 256 pairs per split at each production length.

| Check | Result |
|---|---|
| Alpha/Beta/Gamma/Delta slots | PASS |
| Reversible four-digit codes | All 9,999 |
| CRC32 split partitions | 3,320 / 3,337 / 3,342 |
| Cross-split code overlap | 0 |
| Cross-split entity/subword overlap | 0 across 115 entities |
| Cross-split template overlap | 0 |
| Entity/slot collision | 0 |
| Payload leakage into either question or suffix | 0 |
| Page-0 or local-window record leakage | 0 |
| Numeric-free filler | 1,000 distinct sentences plus five short fillers |
| Archive `:\n` delimiter and assistant `Code: ` anchor | PASS |

Sources: [`stage0a_benchmark.py:56–117`](remapkv/regime2/stage0a_benchmark.py#L56-L117), [146–184](remapkv/regime2/stage0a_benchmark.py#L146-L184), [226–266](remapkv/regime2/stage0a_benchmark.py#L226-L266), [268–343](remapkv/regime2/stage0a_benchmark.py#L268-L343).

### Anti-shortcut integrity — FAIL

Paired accuracy across each 256-pair design cycle:

| Heuristic | Train | Dev | Test |
|---|---:|---:|---:|
| Last tag | 50% | 50% | 50% |
| Target-only last tag | 50% | 50% | 50% |
| First directive tag | 50% | 50% | 50% |
| Optimal rejected-tag inversion, all 27 mappings | 25% | 25% | 25% |
| Tested paired frequency rule | 50% | 50% | 50% |
| **Frequency difference with first-tag fallback** | **75%** | **75%** | **75%** |
| **Directive colon at character index 25** | **100%** | **100%** | **100%** |
| **Shorter directive by word count** | **100%** | 25% | **100%** |

Three independent weaknesses explain these results.

- **Formatting cue.** Every official directive places its first colon at zero-based character 25. Every rejected template places it elsewhere. Selecting that line and retrieving its archived code succeeds on every pair without interpreting confirmation or rejection semantics.
- **Length cue.** On held-out test documents, the rejected directive is always 6–20 characters longer. Choosing the shorter directive succeeds on **256/256 pairs at both lengths**, using either character or Qwen token counts.
- **Position cue.** The inactive third target record always occupies archive record 2 or 3. A rule selecting the first suffix tag belonging to `{Alpha, last archived target Beta/Gamma}` achieves **166/256 at 4K** and **183/256 at 16K**.

The existing test at [`test_regime2_stage0.py:866–879`](remapkv/tests/test_regime2_stage0.py#L866-L879) exercises weaker isolated heuristics and fixes the frequency tie fallback to Alpha.

These shortcuts still require archive payload retrieval. They compromise the intended measurement of update interpretation.

## 4. Lossless optimization audit

### Gathered `sparse_attention()` — FAIL on BF16 parity

The token-selection mathematics passed inspection and differential testing.

| Invariant | Result |
|---|---|
| Sink/remote/local deduplication | PASS |
| Oracle page 0 and partially local pages | PASS |
| Empty and sub-page prefixes | PASS |
| `top_k == 0` and excessive budgets | PASS |
| Incremental causal online masking | PASS |
| `L_route` gradient connectivity | PASS |
| FP32 numerical parity | PASS |
| BF16 numerical parity | **FAIL** |

The original implementation at `84350cf:rope_adapter.py:104–105` multiplies FP32-promoted Q/K operands. The new implementation casts the product after BF16 multiplication.

Independent CPU differential probes used seed 19, 12 query heads, two KV heads, head dimension 128, 32 queries, page size 64, top-k four and local window 512.

| Precision | Prefix | Changed top-four selections | Maximum context error |
|---|---:|---:|---:|
| FP32 | 4K | 0/64 | 1.19e-7 |
| FP32 | 16K | 0/64 | 1.19e-7 |
| BF16 | 4K | **5/64** | **0.109741** |
| BF16 | 16K | **5/64** | **0.183105** |

The new reference test at [`test_regime2_stage0.py:270–276`](remapkv/tests/test_regime2_stage0.py#L270-L276) reproduces the changed QK precision, concealing this regression.

Even with identical page scores and selection, split AV accumulation produced a **0.015625** discrepancy against the new full-matrix reference, exceeding the declared `0.01` tolerance.

### Remaining optimizations

| Component | Result | Evidence |
|---|---|---|
| `prefill_pair()` physical independence | PASS | Separate cloned KV storage and concatenated writer states. Mutation isolation verified. [`rope_adapter.py:569–586`](remapkv/regime2/rope_adapter.py#L569-L586) |
| Causal and shifted-position equivalence | PASS on CPU | Independent 28-layer random fixtures at 4K/16K matched KV, writer hidden states, next positions and sparse logits exactly with shift `+128`. |
| Exact SHA-256 preservation | PASS | `hash_prefix_kv()` is source-identical to the baseline. [`rope_adapter.py:71–80`](remapkv/regime2/rope_adapter.py#L71-L80) |
| GPU fingerprint byte coverage | PASS by inspection and emulation | All words covered, strided tensors packed, incomplete tails zero-extended. Triton 3.1 and 3.4 compiled through PTX. Interpreter probes detected mutations at all 34 tested unaligned byte positions and 72 sampled strided positions. [`rope_adapter.py:91–158`](remapkv/regime2/rope_adapter.py#L91-L158) |
| Exact SHA in verification and evaluation pair 0 | PASS | [`stage0a_runner.py:129–155`](remapkv/regime2/stage0a_runner.py#L129-L155), [328–336](remapkv/regime2/stage0a_runner.py#L328-L336) |
| Cached solver mathematics | PASS by derivation and emulation | Correct initial identity, previous-gate reuse and direct adjoint. Emulated maximum state error `0.0`, gradient error `8.34e-7`. [`rope_adapter.py:319–345`](remapkv/regime2/rope_adapter.py#L319-L345), [`core.py:59–129`](remapkv/core.py#L59-L129) |
| PyTorch 2.5.1 fallback | PASS | Actual `2.5.1+cu121` installation lacks `_compile_kernel`. Fallback forward/backward completed with finite gradients. |

**Mutation-detection qualification.** Injected KV corruption raised `AssertionError` with `verify_decoding=True`. The same corruption went undetected with `False`. Pilot execution selects `False` at [`stage0a_runner.py:784`](remapkv/regime2/stage0a_runner.py#L784). Trained evaluation maintains separate cache checks.

### Resource parity and Step-0

The resource-profile functions remain source-identical to the baseline.

| Metric | Maximum deviation |
|---|---:|
| Trainable parameters | 0.2393% |
| Online adapter FLOPs/token | 0.2611% |
| Nominal recurrent request FLOPs, 4K | 0.2088% |
| Nominal recurrent request FLOPs, 16K | 0.5384% |
| Dense Step-0 maximum logit difference | **0.0** |
| Sparse Step-0 maximum logit difference | **0.0** |

All four trainable arms passed Step-0 equivalence. The FLOP figures retain their original analytical accounting convention, subject to the P2 finding.

## 5. Frozen asset and whitelist

**Frozen asset — PASS**

```text
c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98
```

The baseline, audited commit and working-tree `remapkv/phase2_benchmark.py` agree.

**Commit isolation — PASS**

| Commit | Changed files |
|---|---|
| `97db086` | Three authorized Python files |
| `84d6516` | Three workflow Markdown files exclusively |
| `52c4ebc` | Four authorized Python files |

The full range contains seven paths, comprising exactly four authorized Python files and three separately committed documentation files. `git diff --check` passed.

## 6. Verification limits and recommendation

The complete Stage 0A test module produced **297 passed, 3 skipped** using PyTorch 2.8 CPU with memory-backed temporary test files. Additional probes exercised PyTorch 2.5.1.

CUDA hardware and pretrained Qwen2.5-1.5B weights were unavailable. Consequently, native CUDA kernel execution, production GPU numerical equivalence, peak VRAM and pretrained oracle competence remain independently unverified.

**Recommendation: Block pilot acceptance.** Resolve the direct-pilot verification bypass, contradictory verification evidence, benchmark shortcuts and BF16 routing regression before treating Stage 0A v4 as scientifically validated or lossless.

Repository contents remained unchanged throughout the audit.