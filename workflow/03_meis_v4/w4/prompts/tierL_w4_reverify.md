# Tier-L Diff-Only Re-Verification Prompt — MEIS v4 Wave 4 (Pass 2 of 3 Cap)

Respond strictly in **English**.

## Scope (STRICT DIFF-ONLY — Pass 2 of 3 Cap)
You are verifying **ONLY** the Cycle-1 surgical fixes applied after `workflow/03_meis_v4/w4/reports/tierL_w4_audit_pass1.md`.
**DO NOT launch a fresh greenfield red-team hunt.** Inspect strictly the `git diff` of:
- `workflow/03_meis_v4/w4/aggregate_wave4.py`
- `hegelkv/v4/w4/run_path_b.py`
- `hegelkv/v4/w4/contracts.py`
- `hegelkv/v4/w4/t6_read_probe.py`
- `tests/v4/w4/{test_w4_aggregate,test_w4_path_b,test_w4_contracts,test_w4_t6_probe}.py`

Verify each item from Pass 1:
1. **P0-01**: `both_world_exact` raw numerator/denominator in Path B cohort summary now uses `both_worlds(valid)` (`k/pairs`, NOT `2*pairs`), matching gate output verbatim.
2. **P0-02**: `B1_masked_idf` (and `K=16` filler ranking) removes literal digit-`"4"` numeric token(s) before IDF scoring/normalization, while `B0_w3_idf` and all reader prompts remain unchanged.
3. **P1-02**: NoLiMa bootstrap clusters by canonical family (`exp_id` stripped of trailing `Inv`), preserving original `exp_id` for item matching.
4. **P1-04**: `B2_record_random` matches `B3_public_binding`'s record-page count (+ non-record filler budget).
5. **P1-05**: Cold-system `native_full_kv` serving promotion gate restricted to `length <= 32768`; `64K`/`262K` contrasts reported separately.
6. **P1-06**: `load_ku_w4_items(..., policy="oldest_first")` matches Wave 3's exact `seq_len - 128 if seq_len == 32768 else seq_len` budget.
7. **P1-08**: `t6_read_probe.py` writes with `open("x")` (exclusive creation) and records unique `run_id`.
8. Protected boundary `git diff --stat 744ff24` remains completely empty across protected paths.

## Output Format
1. **Verdict**: `PASS_P0_ZERO` or `FAIL_P0_OPEN`.
2. **Verification Table**: ID (`P0-01`, `P0-02`, `P1-02`, `P1-04`, `P1-05`, `P1-06`, `P1-08`, `BOUNDARY`), status (`CLOSED` / `OPEN`), exact `file:line` & test evidence.
3. Any remaining blocker (strictly real-runtime within the fixed items above).
