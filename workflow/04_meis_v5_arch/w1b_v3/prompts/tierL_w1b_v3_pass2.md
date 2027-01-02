# Tier-L Pass 2 Read-Only Audit (DIFF-ONLY) — MEIS v5 Week-1b-v3

This is a **DIFF-ONLY** verification of Pass-1 fixes (NOT a greenfield red-team hunt). Do NOT modify any files, do NOT run GPU jobs or pytest sweeps. Respond in **English** with `VERDICT: PASS_P0_ZERO` or `VERDICT: P0_FOUND` and a 3-row status table.

Check the 3 Pass-1 items from `workflow/04_meis_v5_arch/w1b_v3/reports/tierL_w1b_v3_pass1.md`:
1. **P0 (`meis_v5/arms.py:413-421`, `tests/v5/test_week1b_v3.py`)**: `rank_stratified_pages` is explicitly documented and scoped as a key-rank-balanced (`4-low + 4-high`) layout for non-M7 panels (`f1_isolated`, `f2_M4`, `f1_std`), while `random_balanced_pages` (which shuffles `live_phys` in `physical_pos` order with `family_id` seed) is the verified physical-matched M7 counterfactual layout (asserting `raw_pages[0] == raw_pages[1]`). Confirm zero cheating/leakage and that the test comment accurately distinguishes the two invariants.
2. **P1 (`meis_v5/arms.py:726-753`)**: Confirm `exhaustive_dir_acc` and `exhaustive_dir_mean_margin` are computed from the committed `conditional` query (NOT the gold-binding `address`), while `stages["bucket"]` stays supervised on `address`.
3. **P1 (`meis_v5/train_week1b_v3.py:196-200`)**: Confirm resuming at an interrupted scheduled eval step retries `checkpoint(meta["step"])` when `meta.get("last_dev_step") != meta["step"]`.
