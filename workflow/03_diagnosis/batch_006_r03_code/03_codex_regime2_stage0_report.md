## Stage 0A foundation implemented

Created exactly the five whitelisted files.

| File | Implementation |
|---|---|
| `remapkv/regime2/__init__.py` | Package initialization |
| `remapkv/regime2/rope_adapter.py` | Frozen Qwen2, causal FP32 writer, pre-RoPE injection, sparse GQA routing, state interventions |
| `remapkv/regime2/stage0a_benchmark.py` | Counterfactual pairs, split isolation, evidence interventions, position translation |
| `remapkv/regime2/stage0a_runner.py` | Training, verification, greedy evaluation, telemetry and kill-switch |
| `remapkv/tests/test_regime2_stage0.py` | Comprehensive numerical and integration tests |

## Verification results

| Check | Result |
|---|---|
| New tests | **51 passed in 5.74s** |
| Full regression suite | **465 passed in 240.70s** |
| Existing 414 tests | **414/414 passed** |
| Torch 2.5.1 + Transformers 4.57.6 compatibility | **51 passed** |
| BF16 tiny-model 4K and 16K smoke | **PASS** |
| Step-zero adapter maximum logit difference | **0.0** |
| Historical prefix KV mutation | **Zero** |
| Real Qwen tokenizer validation | **10,096 pairs passed** |

The full suite produced one non-failing cuBLAS initialization warning. No tests were skipped.

## Resource parity

Production Qwen2.5-1.5B configuration, with estimated FLOPs combining online reads and amortized prefix writes.

| Adapter | Trainable parameters | FLOPs/token | Parameter Δ | FLOPs Δ |
|---|---:|---:|---:|---:|
| ATTUNER Q-LoRA | 417,792 | 835,584 | −1.69% | +3.27% |
| Recurrent residual | 424,979 | 809,111 | 0.00% | 0.00% |
| GDN residual | 424,992 | 808,642 | +0.003% | −0.06% |
| ReMapKV | 424,979 | 809,111 | Reference | Reference |

**All four adapters satisfy both ±8% constraints**, including on the tiny configuration.

## 16K memory canary

A randomly initialized **1,543,714,304-parameter** Qwen2 model with production dimensions completed two BF16 optimizer steps and greedy decoding on the local RTX 4060 using the cluster software versions.

- Peak allocated training memory — **4,502.77 MiB**
- Peak reserved memory — **4,994 MiB**
- Historical KV — **448 MiB**

The pretrained weights were unavailable locally. Real-model oracle competence and transfer accuracy remain unverified.

## Cluster launch

**One-item verification canary**

```bash
python -m remapkv.regime2.stage0a_runner \
  --verify-only \
  --model-path /home/erzhu419/models/Qwen2.5-1.5B-Instruct \
  --seq-len 4096 --eval-pairs 1 \
  --device cuda --dtype bf16 \
  --out-json /tmp/stage0a_canary.json
```

**Locked Stage 0A pilot**

```bash
python -m remapkv.regime2.stage0a_runner \
  --pilot --arm all \
  --seed 31 32 33 \
  --seq-len 4096 16384 \
  --steps 1500 --batch-size 4 --eval-pairs 1024 \
  --device cuda --dtype bf16 \
  --out-json /tmp/stage0a_pilot.json
```

Implementation choices worth noting: the seventh arm is the verification-only oracle reader, state swaps remain ReMapKV inference interventions, and the near-chance evidence-removal threshold is 1% individual exact accuracy.

## Integrity

- Frozen `phase2_benchmark.py` SHA-256 **matches exactly** — `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`.
- Zero existing tracked-file modifications.
- No archived ledger edits.
- No commit or push.

**Ready for the pretrained cluster canary.**