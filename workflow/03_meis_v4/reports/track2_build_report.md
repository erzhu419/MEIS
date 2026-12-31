Implemented and committed MEIS v4 Track 2 on `v4/track2-systems`.

**Commit:** `8d75ccbc5a4161cf66a98be994eb4cd4cc827ae2`

### Files created

- `hegelkv/v4/track2_recompress.py`
- `hegelkv/v4/track2_triton_offload.py`
- `hegelkv/v4/run_track2.py`
- `hegelkv/tests/test_v4_track2.py`

### Verification

| Check | Result |
|---|---|
| CUDA + Triton pytest | **32 passed** |
| CPU-only pytest | 17 passed, 15 skipped |
| Prefix digest immutability | Passed |
| Triton decode and routing parity | Passed |
| Ampere `sm_86` compilation | Zero spills |
| Systems benchmarks | Exercised 16K–256K |

The 256K Qwen-3B offload benchmark completed with **9 GiB pinned RAM**, approximately **554 MiB peak GPU allocation**, and measured hit rates of 0%, 75%, and 90%. All three GPU-resident variants correctly reported OOM on the available RTX 4060.

Pretrained-model accuracy recovery remains unevaluated.

**Whitelist compliance:** The commit contains exactly the four requested files. Five pre-existing untracked `workflow/` files remain untouched. No frozen files changed.