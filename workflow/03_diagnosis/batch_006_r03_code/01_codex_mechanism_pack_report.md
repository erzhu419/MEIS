Implemented all three Path A diagnostics on `meis-v2-concentric-kv`.

| Mechanism | Result |
|---|---|
| M1 — A2-DZ | Shared eager/Triton deadzone gate, preserved decay and raw-logit supervision, corrected nuisance write mass. |
| M2 — Margin decomposition | Read-only checkpoint evaluator with full-page margins, correction removal, donor/host interchange, paired shifts, JSON and optional NPZ output. |
| M3 — CVA-clean | Per-query pre-residual displacement with detached context and gradients preserved through both \(F_Q\) evaluations. |

Both training flags are opt-in, diagnostic-only, and excluded from confirmation.

**Verification**

- **414 passed, 0 failed, 0 skipped** in 236.73 seconds. The checkout contains 399 existing tests plus 15 new tests.
- CUDA FP32 eager-versus-Triton parity at `C=16`:

| Comparison | Maximum absolute difference |
|---|---:|
| Forward | `2.09e-7` |
| Backward | `4.77e-7` |
| State interchange | `9.54e-7` |

**Zero Triton fallbacks.** All differences satisfied the `1e-5` tolerance.

All four archived 4K pilot checkpoint replays matched their original 2,048-pair accuracy exactly. Fresh 16K smoke checkpoints also passed across all 512 remote pages. Archived confirmation checkpoints were unavailable locally.

The frozen benchmark SHA-256 remains exactly `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`.

Only the seven whitelisted files changed. Archived ledgers remain untouched. No commit or push was performed.