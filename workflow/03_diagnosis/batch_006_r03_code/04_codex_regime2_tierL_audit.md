# Verdict — **FAIL**

**P0: 2 · P1: 3 · P2: 2**

Audited commit `a6dcac5` against parent `8b4e7ee` on `meis-v2-concentric-kv`, using the [Turn-7 §3–§4.1 blueprint](workflow/03_diagnosis/batch_005_turn6_confirm_5seed/07_web_turn7_diagnosis.md#L280).

**Hold the competitive pilot.** The core adapter implementation is sound, but compute parity and the scientific decision gate are insufficient.

## P0 — Blocking findings

### P0-1. FLOP parity is materially incorrect

[rope_adapter.py:244–262](remapkv/regime2/rope_adapter.py#L244) combines one online token with one amortized prefix token. [stage0a_runner.py:85–92](remapkv/regime2/stage0a_runner.py#L85) accepts this surrogate.

Using the implementation’s own FLOP ledger with 32 online tokens gives:

| Arm | Parameters | 4K FLOPs | 16K FLOPs | 16K deviation |
|---|---:|---:|---:|---:|
| Q-LoRA | 417,792 | 26.74M | 26.74M | **−56.76%** |
| Residual recurrent | 424,979 | 34.83M | 61.84M | 0% |
| GDN residual | 424,992 | 32.91M | 54.17M | **−12.41%** |
| ReMapKV | 424,979 | 34.83M | 61.84M | Reference |

Parameter parity passes. Workload-weighted compute parity fails Turn-7 §3.4. The [existing parity test](remapkv/tests/test_regime2_stage0.py#L258) repeats the same accounting error.

### P0-2. The kill-switch permits false `GO` decisions

[stage0a_runner.py:289–316](remapkv/regime2/stage0a_runner.py#L289) measures zero-state and exchanged-payload performance. [Lines 370–420](remapkv/regime2/stage0a_runner.py#L370) omit both from the decision.

I directly exercised `evaluate_stage0a_gate()`:

| Injected condition | Actual decision |
|---|---|
| Zeroing state preserves the entire advantage | **GO** |
| Swapped-payload paired accuracy equals 0% | **GO** |
| Swapped-payload metric entirely absent | **GO** |
| Insufficient shuffled-state degradation | STOP |

This contradicts the state-destruction and evidence-tracking requirements in [Turn-7:524–526](workflow/03_diagnosis/batch_005_turn6_confirm_5seed/07_web_turn7_diagnosis.md#L524).

## P1 — Methodological findings

| Finding | Evidence |
|---|---|
| **Pilot eligibility is under-enforced.** Reused seeds 21–23 and uniformly disabled routing supervision independently received `GO`. Production identity relies on configuration dimensions. | [runner:358–379](remapkv/regime2/stage0a_runner.py#L358), [481–483](remapkv/regime2/stage0a_runner.py#L481) |
| **Verification coverage is overstated.** Pilot rows inherit prefix-hash results from an untrained development control. Trained decoding runs without hash verification. Oracle competence also comes exclusively from development examples. No actual KV mutation was observed. | [runner:96–165](remapkv/regime2/stage0a_runner.py#L96), [471–492](remapkv/regime2/stage0a_runner.py#L471) |
| **Sham-update shortcut.** The sham always precedes the final valid directive. Selecting the last record tag identified the active pointer in 100% of sampled worlds, without interpreting negation or rejection. | [benchmark:188–191](remapkv/regime2/stage0a_benchmark.py#L188), [259–268](remapkv/regime2/stage0a_benchmark.py#L259) |

## P2 — Test and robustness gaps

1. [Tests:374–387](remapkv/tests/test_regime2_stage0.py#L374) use relation names as a proxy for templates and omit comprehensive distractor-code and token-sequence leakage assertions.
2. [Runner:377–379](remapkv/regime2/stage0a_runner.py#L377) raises `KeyError` on missing supervision metadata such as `dtype`, instead of returning `INVALID`.

## Verified passing contracts

| Contract | Result |
|---|---|
| Existing frozen assets | **PASS** — All 902 parent-tracked files independently matched their Git blobs, including 29 archived run files. All 132 manifested raw shards passed SHA-256 verification. |
| Frozen `phase2_benchmark.py` | **PASS** — Exact requested SHA-256 `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`. |
| Pre-norm, pre-RoPE query injection | **PASS** — [adapter:69–83](remapkv/regime2/rope_adapter.py#L69), [329–340](remapkv/regime2/rope_adapter.py#L329). |
| Real all-layer prefix KV hashing | **PASS** — [adapter:57–66](remapkv/regime2/rope_adapter.py#L57), [365–398](remapkv/regime2/rope_adapter.py#L365). |
| Causal FP32 writer, 32-token blocks, partial flush | **PASS** — [adapter:164–191](remapkv/regime2/rope_adapter.py#L164), [304–327](remapkv/regime2/rope_adapter.py#L304). No forbidden metadata enters writes. |
| Genuine shared residual intervention | **PASS** — [adapter:329–356](remapkv/regime2/rope_adapter.py#L329). Q/K/V and MLP consume the perturbed stream. |
| Differentiable routing and uniform default loss | **PASS** — [adapter:98–126](remapkv/regime2/rope_adapter.py#L98), [runner:29–46](remapkv/regime2/stage0a_runner.py#L29). Identical `64/4/512` budgets on adapted layers. The remaining 24 layers are dense. |
| Split isolation and payload leakage | **PASS** for complete payloads — [benchmark:56–96](remapkv/regime2/stage0a_benchmark.py#L56), [137–153](remapkv/regime2/stage0a_benchmark.py#L137), [265–270](remapkv/regime2/stage0a_benchmark.py#L265). No complete string or token-sequence leakage across 1,152 sampled worlds. Individual token overlap exists. |
| Oracle isolation | **PASS** — [adapter:361–364](remapkv/regime2/rope_adapter.py#L361), [runner:173–185](remapkv/regime2/stage0a_runner.py#L173). Gold pages supervise the loss and never force competitive routing. |
| Paired confidence interval and principal numerical thresholds | **PASS** — [runner:395–413](remapkv/regime2/stage0a_runner.py#L395), subject to P0-2. |

## Independent execution evidence

- **47/47 CPU tests passed**, with CLI report files held in memory to preserve read-only operation.
- Additional 28-layer, reduced-width, 4K Qwen fixture with production layer indices and routing budget passed.
- All four zero-initialized adapters matched the frozen sparse reference exactly. Dense versus native maximum absolute difference was `1.08e-6`.
- Answer CE, routing CE and KL independently produced finite, nonzero initial gradients in every arm. All trainable tensors received nonzero gradients after one update. Backbone gradients remained absent.
- Prefix hashes remained identical after active adaptation.

**Limitations:** Production Qwen2.5-1.5B weights were unavailable locally. Tokenizer checks used TinyTokenizer and a locally available Qwen-family tokenizer. The separate faithful all-layer ATTUNER protocol remains outside this seven-arm implementation. The audited commit also adds a new M4 ledger without modifying existing ledgers.

**Final disposition — FAIL. Do not release Stage 0A competitive scaling until both P0 findings are resolved.** No repository files were modified.