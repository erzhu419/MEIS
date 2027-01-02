Implemented Week-1b-v4 across all six whitelisted files.

- `config.py` — prototype validation and backward-compatible checkpoint serialization.
- `arms.py` — stable record-ID grouping, K=4 FP32 prototypes, indexed exhaustive supervision, and independent layout controls.
- `eval_regime_s.py` — two- and three-tuple evaluation variants.
- `train_week1b_v4.py` — C4-only trainer with the 1,800-second cap and resume support.
- `test_week1b_v3.py` — exactly one omission-set change.
- `test_week1b_v4.py` — numerical, gradient, isolation, membership, parity, and resume tests.

**Verification:** All six files passed `py_compile`. Frozen code and `_binding_vectors` remain unchanged. Pre-existing workflow changes were preserved.

**Pytest pending.** Automatic approval review blocked transferring the private source and test trees. I requested approval to transfer only the six-file changes to the existing `jtl311linux` checkout. Pytest will then be dispatched through `scheduleurm`.

No local pytest or GPU training was run. No scheduler task ID has been issued yet.