## Stage A implemented — verification passed

Created exactly the three whitelisted files.

| File | Implementation |
|---|---|
| [nope_router.py](remapkv/regime2/nope_router.py) | Exact token-decay GDN, all seven router arms, controlled ablations, causal state cuts and initialization fingerprints |
| [nope_router_runner.py](remapkv/regime2/nope_router_runner.py) | Exchangeable and crossed benchmarks, prompt oracle, cached training, validation, intervention metrics, rebinding and provenance ledger |
| [test_nope_router.py](remapkv/tests/test_nope_router.py) | Mathematical parity, gradients, causal isolation, vocabulary integrity, metrics and end-to-end smoke tests |

### 1. Test results

| Suite | CPU | CUDA-enabled |
|---|---|---|
| `test_nope_router.py` | `58 passed in 5.66s` | `99 passed in 7.84s` |
| `test_gate0_math.py` | `24 passed in 1.62s` | `24 passed in 1.68s` |

**Zero failures.** CUDA verification used an NVIDIA GeForce RTX 4060 Laptop GPU.

### 2. Offline CLI smoke

All seven arms ran with `--check-prompt-oracle`, `--protocol exchangeable` and `--crossed-eval`.

```text
JSON parsed, arms = 7
JSONL parsed, rows = 16 {'oracle': 2, 'pair': 7, 'crossed': 7}
prefix_kv_immutable = True
route/frozen_gen/copy_gen pred_exchange_rate = {1.0}
c0_static route/frozen_gen/copy_gen genuine_donor_redirect = {0.0}
query_blind crossed_both_targets_quartet = 0.0
tiny CLI + parsing (after imports) = 1.331s
```

Cold-process runtime was 5.550 seconds including imports. An additional GPU smoke at **4K and 16K** passed all integrity checks and parsed 25 JSONL records.

Both smoke runs captured serialized outputs in memory to respect the strict file whitelist.

### 3. Frozen-file integrity

```text
frozen git diff exit = 0
remapkv/core.py: OK
remapkv/phase2_benchmark.py: OK
remapkv/regime2/rope_adapter.py: OK
remapkv/regime2/stage0a_benchmark.py: OK
remapkv/regime2/stage0a_runner.py: OK
```

All five SHA-256 hashes match their starting values, including both supplied frozen hashes.

The only new Git status entries are:

```text
?? remapkv/regime2/nope_router.py
?? remapkv/regime2/nope_router_runner.py
?? remapkv/tests/test_nope_router.py
```

The workspace already contained 35 unrelated status entries. I preserved them unchanged.

### 4. Implementation decisions

- Used the explicitly enumerated **8/2/2 template families**, totaling 12.
- Preserved zero-gate GDN gradients by disabling the frozen core’s no-op shortcut for the discarded Gram calculation.
- Undefined conditional retention is serialized as `null` when no original pair succeeded.

**Stage A correctness checks are green.** Full production Qwen training and performance evaluation remain for the subsequent experimental stages.