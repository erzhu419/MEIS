Implemented Route B on `meis-v3-hegel-kv`, covering Candidate B, both ablations, synthetic-only training, zero-shot evaluation, and the 3B reader ceiling diagnostic.

### Files created

| File | Lines |
|---|---:|
| `hegelkv/sota_bench/synth_nl_gen.py` | 452 |
| `hegelkv/sota_bench/kvbind_nl.py` | 464 |
| `hegelkv/sota_bench/train_eval_kvbind_nl.py` | 569 |
| `hegelkv/sota_bench/diag_qwen3b_ceiling.py` | 655 |
| `hegelkv/tests/test_kvbind_nl.py` | 418 |
| **Total** | **2,558** |

### Verification

- **Compilation** — All five files passed `python3 -m py_compile`.
- **CPU pytest** — **7 passed in 4.60 seconds**.
- **End-to-end smoke tests** — Passed feature caching, all three training variants, checkpoint reload, zero-shot evaluation, and both diagnostic suites using tiny CPU models and synthetic fixtures.
- **Frozen boundaries** — Exactly five new status entries. All 174 pre-existing entries remain unchanged. `r6_qwen_adapter.py` was already identical to `HEAD` and remains untouched.

### Tier-L audit notes

- Feature extraction consistently uses zero-based decoder blocks 12 and 20, with truncation before device transfer and row-by-row encoding.
- Gradient checkpointing defaults to disabled. Activation thresholds are selected exclusively on synthetic validation data.
- Inactive modulation verifies exact stock slate and generated-token identity.
- Existing R6 parity data covers retained 16K and evicted 4K. Evicted 16K requires the supplied 1.5B model and three checkpoints for route computation.
- The 3B diagnostic implements the 10.2 GiB allocator guard, dynamic late-layer selection, and configurable chunked prefill.

**Remote verification remains outstanding.** No CUDA commands, model downloads, or real-model benchmarks were run locally. Actual SM75 peak VRAM and reader ceiling results therefore remain unverified.

Neon can enable CUDA router tests on `jtl311linux` GPU1 with:

```bash
CUDA_VISIBLE_DEVICES=1 KVBIND_NL_TEST_DEVICE=cuda PYTHONPATH=. \
pytest -q hegelkv/tests/test_kvbind_nl.py
```

No existing files were edited or committed.