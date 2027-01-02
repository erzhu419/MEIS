Implemented Week-1b-v5 across all six whitelisted files.

- **`config.py`** — Added singleton CE settings, validation, and backward-compatible checkpoint serialization.
- **`arms.py`** — Reused exhaustive scores for the FP32 singleton anchor inside `stages["bucket"]`. Preserved natural diagnostics, inference, and legacy monkeypatch behavior.
- **`train_week1b_v5.py`** — Added the C4-only trainer with the locked defaults and step-zero recovery guard.
- **`test_week1b_v3.py` and `test_week1b_v4.py`** — Updated only the specified omission sets.
- **`test_week1b_v5.py`** — Added eight deterministic CPU test cases covering loss equivalence, gradients, BF16, checkpoint compatibility, leakage, and resume.

**Verification**

- `py_compile` passed for all six files.
- `git diff --check` passed.
- `_binding_vectors` and all frozen code remain unchanged.
- The existing `workflow/ROADMAP.md` modification and untracked workflow files were left untouched.

No local pytest or compute jobs were launched. The full suite awaits the scheduled `jtl311linux` run.