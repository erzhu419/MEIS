## Stage A audit closure — PASS

All **1 P0 and 7 P1 findings** are fixed across the three whitelisted files.

| Finding | Verification |
|---|---|
| P0-01 | Vault-only shortcut limited to 50% on updated targets at both 4K and 16K |
| P1-01 | FP32 maximum errors for M, G and decay gradients were all zero on CPU and CUDA |
| P1-02 | Informative exchange counts and conditional rates exported, including null handling |
| P1-03 | Page-granular isolation documented and tagged |
| P1-04 | Separate control, revision and pooled preservation metrics verified |
| P1-05 | Deterministic presentation-order SHA-256 verified |
| P1-06 | Validation CE and all six per-arm timing fields exported |
| P1-07 | Legacy and 16K crossed panels reuse trained checkpoints and copy calibration |

### Verification results

- **CPU:** 89/89 tests passed.
- **CPU + CUDA:** 131/131 tests passed.
- **Additional CUDA Gate 0:** 24/24 tests passed.
- **Offline tiny CLI:** Both requested smoke and extended 16K transfer passed. All 38 JSONL records validated.
- **Checkpoint reuse:** Confirmed identical training and calibration hashes across matched 251-step runs with and without legacy evaluation.

### File integrity

All five frozen SHA-256 hashes match both HEAD and the audit.

Only the three whitelisted files were edited. Pre-existing untracked artifacts under `remapkv/runs/` remain untouched. The complete Git status is identical to its starting state.

Per-arm timings exclude shared prefill and KV audits, which remain included in aggregate wall time. This accounting convention is documented in the JSON report.

**All eight findings are closed. No Stage B training was launched.**