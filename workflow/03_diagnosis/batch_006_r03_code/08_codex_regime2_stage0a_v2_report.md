Implemented Stage 0A v2 in all four whitelisted files. **All 571 tests passed**, including CUDA and Triton tests. Both pretrained verification panels passed the requested gates.

## Pretrained Qwen2.5-1.5B-Instruct results

Measured locally using BF16 on an RTX 4060 Laptop GPU, with 10 paired examples per length and seed 31.

| Metric | 4K | 16K |
|---|---:|---:|
| Oracle both-worlds exact | **100%** | **90%** |
| Dense frozen | 60% | 20% |
| Sparse frozen | 60% | 0% |
| Oracle headroom | 40 pp | 90 pp |
| Stripped exact | 0% | 0% |
| Prefix KV immutable | PASS | PASS |
| Zero-adapter max absolute difference | 0.0 | 0.0 |
| Resource parity | PASS | PASS |
| Verification | **PASS** | **PASS** |

The 16K oracle achieved 9/10, one pair short of your reported 10/10. I refined the wording during canary development, so these results should be treated as engineering validation. The full pilot remains unrun.

## Exact 28-layer resource parity

Implemented rank-8 ATTUNER Q-LoRA and rank-7 factorized recurrent readers with an 18-dimensional writer bottleneck and shared FP32 32×32 state.

Request FLOPs use the existing 32-online-token accounting convention.

| Adapter | Trainable parameters | Online FLOPs/token | Prefix FLOPs/token | 4K request FLOPs | 16K request FLOPs |
|---|---:|---:|---:|---:|---:|
| `attuner_qlora` | 688,128 | 1,376,256 | 0 | 44,040,192 | 44,040,192 |
| `residual_recurrent` | 686,485 | 1,372,672 | 2,414.8125 | 53,816,576 | 83,489,792 |
| `gdn_residual` | 686,756 | 1,372,672 | 2,442.25 | 53,928,960 | 83,939,328 |
| `remapkv` | 686,485 | 1,372,672 | 2,414.8125 | 53,816,576 | 83,489,792 |

- **Maximum parameter deviation** — 0.2393%.
- **Maximum online FLOP deviation** — 0.2611%.
- **Maximum recurrent request FLOP deviation** — 0.5384%.
- Residual recurrent matches ReMapKV exactly.
- ATTUNER retains `static_zero_prefix_write_flops=True`.

## 16K BF16 peak VRAM

| Measurement | Peak allocated |
|---|---:|
| Tiny three-layer CUDA canary | 78.29 MiB |
| Offline 28-layer production configuration | 4,500.40 MiB |
| Pretrained verification | 4,497.78 MiB |
| Pretrained ReMapKV training and evaluation | **4,999.04 MiB** |

The pretrained training canary used one optimizer step followed by evaluation. Peak allocation was **5.24 GB**, with 5.68 GB reserved. All eight trained-evaluation KV immutability checks passed.

## Benchmark and runner

- Page zero is permanently visible and excluded from remote ranking.
- Oracle attention isolates the sink, gold page, local window and causal online tokens.
- All 28 layers participate by default.
- The 115 project names have disjoint Qwen subwords.
- All 960 production-tokenizer validation pairs passed placement and leakage checks.
- Naive last-tag paired accuracy is exactly **50%**.
- Default loss weights are `lambda_kl=0.0` and `lambda_route=0.5`. Positive KL remains supported and tested.
- Single-arm shards and `--merge-reports` are supported. The 24-shard merge test passed.
- The existing pilot kill-switch implementation is byte-for-byte unchanged.

## Final repository verification

| Check | Result |
|---|---|
| Stage 0A pytest | **157 passed** in 17.41s |
| Full remapkv pytest | **571 passed** in 244.80s |
| Failed or skipped tests | 0 |
| `git diff --check` | PASS |
| Modified files | Exactly four |
| Commit or push | None |

The full suite emitted one non-failing cuBLAS context initialization warning.

Frozen `phase2_benchmark.py` SHA-256 matches exactly.

```text
c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98
```

All changes remain uncommitted.