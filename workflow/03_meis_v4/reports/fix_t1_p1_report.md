Committed as `2bbc57f` on `v4/track1-asym-portal`. Only the three whitelisted files changed.

All requested fixes are implemented, including honest R6 reporting, optimizer-step-based warmup, `t1_sham_wkeep`, and historical protected-path checks.

**Verification passed**
- `pytest -q hegelkv/tests/test_v4_track1.py` — **16 passed**.
- Two-step synthetic R6 smoke — `effective_use_o_inner=false`, `effective_outer_dropout_p=0.0`, `portal_warmup_steps=1`.
- Both invalid CLI cases rejected before training.
- Protected paths unchanged against `744ff24`.

AMP-skipped updates are logged and retried. The new sham arm uses an additional partitioner pass to preserve exact pure weights.

Verification ran on CPU because CUDA was unavailable. Existing untracked workflow files remain untouched.