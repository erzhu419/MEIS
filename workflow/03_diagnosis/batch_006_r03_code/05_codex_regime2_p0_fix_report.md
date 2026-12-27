## All seven Tier-L findings resolved

**Both requested test suites passed with CUDA enabled.** All four trainable arms satisfy their applicable ±8% parity requirements.

### Updated resource parity

Production [Qwen2.5-1.5B-Instruct configuration](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/raw/main/config.json), with 32 online tokens per request.

| Arm | Trainable params | Online FLOPs/token | Prefix FLOPs/token | 4K adapter FLOPs | 16K adapter FLOPs | 16K deviation |
|---|---:|---:|---:|---:|---:|---:|
| `attuner_qlora` | 417,792 | 835,584 | 0 | 26,738,688 | 26,738,688 | −56.95% |
| `residual_recurrent` | 424,979 | 806,912 | 2,214.6875 | 34,892,544 | 62,106,624 | 0.00% |
| `gdn_residual` | 425,248 | 806,912 | 2,242 | 35,004,416 | 62,554,112 | **+0.72%** |
| `remapkv` | 424,979 | 806,912 | 2,214.6875 | 34,892,544 | 62,106,624 | Reference |

**Total request FLOPs including the frozen backbone**

| Arm | 4K | 16K |
|---|---:|---:|
| `attuner_qlora` | 12,298,039,197,696 | 66,212,746,887,168 |
| `residual_recurrent` | 12,298,047,351,552 | 66,212,782,255,104 |
| `gdn_residual` | 12,298,047,463,424 | 66,212,782,702,592 |
| `remapkv` | 12,298,047,351,552 | 66,212,782,255,104 |

- Maximum parameter deviation across all four arms — **1.69%**
- Maximum online FLOP deviation — **3.55%**
- Maximum recurrent request FLOP deviation — **0.32% at 4K, 0.72% at 16K**
- Static Q-LoRA explicitly reports `static_zero_prefix_write_flops=True`.

The ledger counts two FLOPs per MAC, exact Cholesky arithmetic and logical causal attention. It excludes elementwise operations, pooling and page ranking. GDN uses a shared nonlinear key/value projection while preserving its 32×32 state.

### Audit closure

| Finding | Result |
|---|---|
| P0-1 | PASS — workload-weighted compute parity |
| P0-2 | PASS — shuffled-state, zero-state, swapped-payload and evidence-removal enforcement |
| P1-1 | PASS — fresh paired seeds, positive uniform routing supervision, matched architecture and locked budgets |
| P1-2 | PASS — trained-evaluation KV hashing and held-out oracle verification |
| P1-3 | PASS — balanced sham placement, last-tag heuristic achieves **50%** |
| P2-1 | PASS — full template, distractor and token-sequence isolation tests |
| P2-2 | PASS — structured invalid verdicts for missing metadata |

Additional validation exercised 3,474 malformed or missing report fields. Every case returned `INVALID` or `STOP`.

### Test results

| Command | Result |
|---|---|
| `/usr/bin/python3 -m pytest -q remapkv/tests/test_regime2_stage0.py` | **117 passed** in 7.61s |
| `/usr/bin/python3 -m pytest -q remapkv/tests/` | **531 passed** in 241.37s |

Zero failures and zero skips. The full suite emitted one non-failing cuBLAS initialization warning.

### Integrity

`git diff --stat` contains exactly the four authorized files.

```text
remapkv/regime2/rope_adapter.py
remapkv/regime2/stage0a_benchmark.py
remapkv/regime2/stage0a_runner.py
remapkv/tests/test_regime2_stage0.py
```

Frozen `phase2_benchmark.py` SHA-256 matches exactly.

```text
c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98
```

`git diff --check` passed. No staging, commit or push performed.

**The implementation is ready for the pretrained canary.** Production weights were unavailable locally, so pretrained oracle competence and pilot transfer accuracy remain unverified.