## Stage 4B harness implemented — Step 1 PASS

The RNG confound is fixed across all six arms. Joint calibration, matched η training, post-fusion interference telemetry, and the dedicated canary runner are implemented.

**The full 2,000-step canary was not launched. Gate 2 remains HOLD.**

### CUDA calibration results

Verified on the RTX 4060 Laptop GPU with `perturbation_scale=1.0` and fresh held-out 4K episodes.

| Metric | Result | Required | Status |
|---|---:|---:|---|
| Remote exact copy | 100.00% | ≥99.5% | PASS |
| Local control | 99.61% | ≥90% | PASS |
| Local revision | 99.61% | ≥90% | PASS |
| Attention mass on value token | 0.708325 | — | Measured |
| Local CE | 0.030549 | — | Measured |

### Step-zero checkpoint transfer

| Arm | Remote copy | Local control | Local revision |
|---|---:|---:|---:|
| A0 | 100% | 84.38% | 84.38% |
| A2 | 100% | 95.31% | 95.31% |
| A3 | 100% | 96.09% | 96.09% |
| A4 | 100% | 96.09% | 96.09% |
| A7 | 100% | 95.31% | 95.31% |

All five arms also copied their actually selected 4K pages perfectly. All received the identical shared checkpoint.

**Transfer caveat:** A0 falls below 90% after transfer. The standalone calibration satisfies the requested gate, and every serial arm retains above 95% local accuracy.

### Calibration implementation note

The unchanged benchmark generates only lags 32–39 at 512 tokens. I supplemented those genuine suffixes with unmodified 768-token episodes covering the complete 32–64 range. Calibration used 2,400 standalone steps, early target-class attention alignment, fused copy supervision, and training-only embedding noise. Final evaluation used a separate fresh panel.

### Verification

| Check | Result |
|---|---|
| Full pytest suite | **249 passed, 0 failed, 0 skipped** |
| Standard 4K CUDA smoke | HOLD |
| Contention 4K CUDA smoke | HOLD |
| Batch 001 integrity | 9/9 unchanged |
| Frozen MEIS v1 integrity | 741/741 unchanged |
| Changes outside whitelist | Zero |

The benchmark SHA-256 remains unchanged at `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`.

The dedicated [Stage 4B runner](remapkv/stage4b_canary.py) is ready for separate authorization. Its default invocation includes all three conditions, checkpointed development evaluation, paired intervention ledgers, plateau screening, and automatic matched interaction calculations.