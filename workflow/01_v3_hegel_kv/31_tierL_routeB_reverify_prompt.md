# Tier-L Forensic Re-Verification: Route B (Post Cycle-1 Repair)

**Language requirement**: Write your entire report strictly in **English**.

**Read-Only — Do NOT edit any files!**

Compare the current 5 Route-B files (`hegelkv/sota_bench/{synth_nl_gen,kvbind_nl,train_eval_kvbind_nl,diag_qwen3b_ceiling}.py` and `hegelkv/tests/test_kvbind_nl.py`) against:
- `workflow/01_v3_hegel_kv/31_tierL_routeB_audit.md` (all 2 P0 + 5 P1 + 3 P2 findings)
- `workflow/01_v3_hegel_kv/31_routeB_codex_repair1_report.md`

Verify:
1. **P0-1 FIXED**: `val_noop_exact_rate` uses eligible page-level maxima matching deployment gating; unit-level noop is separated.
2. **P0-2 FIXED**: `val_stale_fp_rate` uses ALL writable negative units (`~labels`); `val_hard_negative_fp_rate` is reported separately; threshold tuning & checkpoint selection use corrected global FPR.
3. **P1-1..P1-5 & P2-1..P2-3 FIXED** accurately with ZERO regressions introduced (especially check `CACHE_SESSIONS = (36, 44)` fits comfortably within `max_seq_len=4096` without dropping/truncating evidence or silently failing!).
4. **Frozen boundaries**: `git diff --stat HEAD -- .` empty; only the 5 whitelisted untracked Route-B files present among code changes.
5. Check the new regression tests in `test_kvbind_nl.py` genuinely catch the old bugs.

End with exact final line: **`VERDICT: PASS_P0_ZERO`** (if 0 open P0s) or **`VERDICT: FAIL_P0_<N>`**.
