Implemented all three upgrades and committed only the four whitelisted files on `v4/track2-systems`.

**Verification:** 61 passed in 9.00s, including all CUDA and Triton tests. No skips or failures.

**64K BF16, K=8 benchmark** on the available RTX 4060 Laptop GPU:

| GPU-resident workload | Routing | Attention | Total |
|---|---:|---:|---:|
| Qwen 1.5B, 28 layers | 0.87 ms | 0.54 ms | 1.60 ms |
| Qwen 3B, 36 layers | 1.68 ms | 1.05 ms | 3.07 ms |

All offload workloads achieved the measured 0%, 75%, and 90% hit rates with verified PCIe accounting. Routing stayed below 4 ms across all eight Triton workloads.

The original RTX 3080 Ti canary remains unverified on that hardware.

**Commit:** `41dfae40cf848ad91f1fec5088babe7e0124e5ed`