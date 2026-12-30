**All 10 audit findings are fixed. All 12 CPU tests passed in 4.93 seconds.**

| ID | Fix | File and line |
|---|---|---|
| P0-1 | Eligible-page no-op gate and separate unit diagnostic | `train_eval_kvbind_nl.py:270–291` |
| P0-2 | Global writable-negative FPR, separate hard-negative FPR and corrected selection | `train_eval_kvbind_nl.py:224–248,299–303` |
| P1-1 | Exact two-sided McNemar p-values in both evaluators | `diag_qwen3b_ceiling.py:285–291`, `train_eval_kvbind_nl.py:438` |
| P1-2 | Chronological evidence sessions and distinct role-specific anchors | `diag_qwen3b_ceiling.py:132–215` |
| P1-3 | Effective routing role separated from auxiliary accuracy | `kvbind_nl.py:326`, `train_eval_kvbind_nl.py:288–303,386–403` |
| P1-4 | Nontrivial recall metrics and configurable longer histories | `synth_nl_gen.py:20–21`, `train_eval_kvbind_nl.py:274–303,538–541,581–588` |
| P1-5 | FP32 triangular solve and immediate finite-logit checks | `kvbind_nl.py:155–162`, `diag_qwen3b_ceiling.py:242–245,275,294–303,326` |
| P2-1 | `M_prev` snapshots and causal invariance regression | `kvbind_nl.py:246`, `test_kvbind_nl.py:208–214` |
| P2-2 | Exhaustive leaf top-K behavior documented | `kvbind_nl.py:400–404` |
| P2-3 | Frozen Oold short-pool semantics and telemetry | `diag_qwen3b_ceiling.py:195–215,218–239` |

**Final verification**

- `python3 -m py_compile` passed for all five files.
- `pytest -q hegelkv/tests/test_kvbind_nl.py` passed all 12 cases on CPU.
- `git diff --stat HEAD -- .` returned empty.
- Only the five whitelisted untracked files changed. All unrelated untracked files retained their baseline metadata.

Real-tokenizer caching defaults to **36–44 sessions**, while tiny runs retain 6–14. The longer range passed offline token-budget checks. Real-tokenizer lengths and CUDA execution remain unverified locally, as requested.