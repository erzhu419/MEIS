VERDICT: PASS_P0_ZERO

| Pass-1 item | Status | Verification |
|---|---|---|
| P0 — M7 page layouts | PASS | `arms.py:408–421`, `test_week1b_v3.py:170–181` correctly distinguish 4-low + 4-high key balance from family-seeded physical matching. `raw_pages[0] == raw_pages[1]` verifies M7 matching. No target or payload leakage found. |
| P1 — Exhaustive diagnostics | PASS | `arms.py:746–759` computes both diagnostics from committed `conditional`, while `stages["bucket"]` retains `address` supervision. |
| P1 — Interrupted eval resume | PASS | `train_week1b_v3.py:196–200` retries incomplete scheduled evaluation before advancing training. |

**Scope note:** The test comment explicitly names isolated/M4 but omits `f1_std`. Layout selection remains caller-controlled.

Read-only static verification. No files modified, GPU jobs launched, or tests executed.