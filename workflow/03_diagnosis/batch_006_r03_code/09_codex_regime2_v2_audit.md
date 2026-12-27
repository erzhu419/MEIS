# Verdict — **FAIL**

**P0: 1 · P1: 1 · P2: 2**

Audited `84350cf` against `8e03d9d` on `meis-v2-concentric-kv`. Read-only throughout.

### Findings

| Severity | Finding |
|---|---|
| **P0** | [Merge verification bypass](remapkv/regime2/stage0a_runner.py#L647-L657). All 24 shards failed sparse headroom, yet merging returned `verified=false` and `gate.decision=GO`. Empty verification and uniform four-layer settings also produced `GO`. |
| **P1** | [Insufficient report consistency validation](remapkv/regime2/stage0a_runner.py#L457-L481). Contradictory unrelated accuracy measurements and a single trained KV check instead of 8,192 both produced `GO`. Pre-existing weakness. |
| **P2** | [Missing shard metadata](remapkv/regime2/stage0a_runner.py#L649-L656) raises `KeyError` instead of structured `INVALID`. |
| **P2** | Strict whitelist violation. The commit contains the four authorized Python files **plus four workflow Markdown files**. |

### Engineering verification

| Check | Result |
|---|---|
| Frozen `phase2_benchmark.py` SHA-256 | **PASS** — exact match |
| Free page-0 sink and oracle isolation | **PASS** |
| All 28 layers participate uniformly | **PASS** |
| Maximum parameter deviation | **PASS** — 0.2393% |
| Maximum online FLOP deviation | **PASS** — 0.2611% |
| Recurrent request FLOP deviation, 4K / 16K | **PASS** — 0.2088% / 0.5384% |
| Residual before `input_layernorm`, query before `q_norm` and RoPE | **PASS** |
| Step-0 difference and prefix KV immutability | **PASS** — `0.0`, identical SHA-256 |
| `evaluate_stage0a_gate()` implementation | **PASS** — byte-identical |

### Benchmark verification

Using the [official Qwen2.5 tokenizer](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/tokenizer.json):

- **115 entities** — zero cross-split subword overlap.
- **24,150 pairs, 579,600 records** — zero sink/local-window violations and zero payload leakage.
- **Last-tag heuristic** — exactly 50% across 6,144 held-out pairs.

**Design caveat:** Inverting the rejected tag achieved 100% paired accuracy, allowing the official update to be ignored.

**Independent tests:** 151 passed, two CUDA tests skipped. Exact numerical checks used a random 28-layer BF16 CPU fixture at both lengths. Pretrained weights were unavailable locally.

**Recommendation:** Block pilot acceptance until merge verification and report consistency fail closed. No files were modified.