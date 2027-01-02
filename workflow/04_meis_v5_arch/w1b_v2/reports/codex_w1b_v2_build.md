Implemented Week-1b-v2 within the five-file whitelist.

| File | Changes |
|---|---|
| `meis_v5/config.py` | Six opt-in fields, validation, legacy checkpoint compatibility |
| `meis_v5/arms.py` | Normalized directory, header attention, genuine-binding gate, forced-page diagnostic |
| `meis_v5/eval_regime_s.py` | Additive F3 error and aliasing diagnostics |
| `meis_v5/train_week1b_v2.py` | New trainer, gradient telemetry, per-arm forecasting and resume |
| `tests/v5/test_week1b_v2.py` | New focused regression and smoke tests |

**Math and invariants reviewed**
- Orthogonal-key margin \(16/\sqrt8=5.657\), giving \(p_{\rm gold}\approx0.9965\).
- Shared differentiable page scoring preserves hit/miss cross-entropy gradients.
- F2/F3 retain header inspection and terminal ranking.
- `_binding_vectors`, loss weights, data mixture, teacher routing and learned NULL policy remain unchanged.

**Verification:** All five files passed `py_compile`. `git diff --check` passed. No pytest or GPU jobs launched.

**Caveat:** The specified `q_bucket` expects 512 features while the conditional address supplies 128. I used zero-padding to preserve the requested projection shape. Its trailing columns receive zero gradients. Runtime parity and regression results remain pending your scheduler run.