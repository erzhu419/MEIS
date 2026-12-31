Implemented all requested P1 and P2 fixes on `v4/track2-systems`.

- Enforced single-query decode and prevented int64 slot wraparound.
- Preserved unexpected non-finite scores while returning zero for fully masked rows.
- Isolated per-generation CUDA peaks and reported `prefill_alloc_mb` separately.
- Enforced saved-route provenance and capped forced pages after filtering and deduplication, including `top_k=0`.
- Added realistic Qwen2 RoPE regression tests.

| RoPE dtype | Maximum error | Required bound |
|---|---:|---:|
| FP32 | 3.97e-7 | < 1e-4 |
| BF16 | 0.0146 | < 0.05 |

**Verification:** `pytest -q hegelkv/tests/test_v4_track2.py` — **45 passed**, including CUDA and Triton tests.

**Commit:** `c62dc9d` — `v4(track2): enforce Q==1 decode guard, int64 slot check, VRAM reset, and route provenance`

Confirmed that the commit contains exactly the four whitelisted files. Pre-existing untracked workflow files remain untouched.