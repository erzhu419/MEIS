Implemented the Week-1b-v3 micro-repair within the five-file whitelist.

**Modified**
- `meis_v5/config.py`
- `meis_v5/arms.py`
- `meis_v5/eval_regime_s.py`

**Created**
- `meis_v5/train_week1b_v3.py`
- `tests/v5/test_week1b_v3.py`

**Verification**
- All five files passed `py_compile`.
- `_binding_vectors` matches `HEAD` verbatim.
- Added tests for 35 and 6,435 balanced partitions, analytical margin moments, FP32 equivalence at `1e-5`, relational attention equivalence at `1e-6`, gradient flow, leakage, forward parity, and checkpoint resume.

**Caveats**
- M7 swaps keys between records. The specified seeded shuffle preserves identical key slots across twins, but cannot guarantee identical physical record placement. I retained the exact prescribed algorithm.
- Numerical tests remain unexecuted. No pytest or GPU jobs were launched.