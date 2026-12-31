# Codex Harness Prompt — Wave 4 Worker 6: Final Bounded T6 Read-Address Probe

Respond strictly in **English**.

## Goal
Implement the single, final bounded T6 slow-memory read-address diagnostic authorized by Turn 11 (`MEIS_v4_Wave4_dispatch.md` / `12_web_turn11_reply.md` Q3.3).

## Strict File Whitelist (DO NOT modify anything else!)
Create ONLY:
1. `hegelkv/v4/w4/t6_read_probe.py`
2. `tests/v4/w4/test_w4_t6_probe.py`

**FORBIDDEN**: Do NOT modify `hegelkv/v4/w3/probes_t5_t6.py`, `hegelkv/v4/w4/contracts.py`, or any existing file. Reuse `hegelkv.v4.w3.probes_t5_t6`, `hegelkv.v4.run_track6`, and `hegelkv.v4.track6_m3_revival` cleanly!

## Exact Requirements

### 1. `hegelkv/v4/w4/t6_read_probe.py`
- Wrap a trained frozen `t6_m3_revived_full` native R2 checkpoint (trained using the exact Wave 2/3 schedule from `hegelkv/v4/w3/run_t8c_probes.py::_native` — 300 steps, batch_size=2, seed-controlled).
- Using **identical frozen gates and identical frozen memory writes** across all 4 passes, intervene strictly on the slow-memory value `M_slow @ addr` supplied to the answer path:
  1. `native`: `M_slow @ q_hat` (unmodified baseline)
  2. `write_key_read`: `M_slow @ k_hat_third` (the normalized third `OBSERVE` key written into `M_slow`!)
  3. `shuffled_write_key`: `M_slow @ k_hat_unrelated` (deranged `k_hat_third` across rows in the batch; fallback to orthogonal/deterministic permutation if batch size 1)
  4. `slow_zero`: exact zeros matching `M_slow @ q_hat` shape/dtype/device
- Fast-memory read, query residual, frozen gates, and decoder remain **100% unchanged** across all 4 arms. Fail closed (`RuntimeError`) if any gate tensor diverges from `native`.
- Evaluate at `--eval-lens 4096 16384` across `--eval-episodes` (default 128), reporting for each arm and length:
  - `q6_acc`, `q7_acc`, `target_acc_mean` (q6/q7), `q6_margin`, `q7_margin`, `target_margin_mean`
  - `q8_acc`, `q9_acc`, `collateral_acc_mean` (q8/q9), `q8_margin`, `q9_margin`
  - `identical_gates: true`, `identical_writes: true`, `slow_read_norm_mean`
- Also compute the exact Turn 11 gate:
  - `reopen_r2`: `True` ONLY if `write_key_read` beats BOTH `native` and `shuffled_write_key` by `>= 5.0 pp` on target accuracy, improves target margins consistently, and degrades collateral by `<= 1.0 pp`.
- CLI flags: `--steps 300`, `--batch-size 2`, `--eval-episodes 128`, `--eval-lens 4096 16384`, `--seed 401`, `--device auto|cuda|cpu`, `--output-json Path`, `--dry-run`.
- Validate finite JSON via `assert_finite_json`.

### 2. `tests/v4/w4/test_w4_t6_probe.py`
Fast CPU test (e.g. `steps=2`, `eval_episodes=4`, `eval_lens=[256]`) verifying:
- All 4 arms run with finite outputs, `identical_gates == True`, `identical_writes == True`.
- `slow_zero` produces `slow_read_norm_mean == 0.0`.
- `shuffled_write_key` uses a genuine derangement (`!=` own row's `k_hat_third` when batch_size >= 2).
- Gate evaluation logic triggers `reopen_r2=True/False` accurately on synthetic metric inputs.

## Verification
Run: `pytest -q tests/v4/w4/test_w4_t6_probe.py`
Check `git status --short` (ONLY the 2 whitelisted files).
