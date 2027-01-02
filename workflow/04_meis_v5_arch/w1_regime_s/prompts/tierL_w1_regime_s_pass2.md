# Tier-L Pass 2 DIFF-ONLY Read-Only Verification — MEIS v5 Week-1 Regime S (`L1-01..L1-07` + Parquet Staging)

**Language Policy**: Respond strictly in **English**.

**Scope**: This is **Pass 2 (DIFF-ONLY)** of the max-3-pass Tier-L milestone audit on `/home/erzhu419/mine_code/MEIS/.meis_v5_wt`.
Verify ONLY that the diff `3b8b583..HEAD` cleanly closes **`L1-01`..`L1-07`** and the **`stage_lm_data.py` parquet rewrite** without introducing any new real-runtime P0 bugs (do NOT launch a fresh greenfield red-team hunt or synthetic disk-tamper probes).

Check each item against `git diff 3b8b583..HEAD`:
1. **`L1-01` (P0)**: All 5 memory-reader arms isolate query segment (`pos >= query_start_idx`) from prefix serialized payloads across both lower and upper stacks whenever `sample.memory is not None`, including standard F1, F2 (`M6`), and 100% revoked F3; sequence baselines keep normal visibility except when `isolate_query_segment=True`; `c1_sparse`/`c1_diff` compete across up to 16 records on F2 while `direct_ptr`/`c2_fixed`/`c4_rtr` stay hard-scoped.
2. **`L1-02` (P0)**: Generated standard F1 & isolated F1 supply `>= 8` binding headers + `16` terminals; access-time fine header projections are computed strictly on inspected headers (`direct_ptr == 16`, `c2_fixed == 16` with `pass2_new == 0`, `c4_rtr == 8 + 8 == 16` via coarse bucketed directory with dense supervision & zero label peeking).
3. **`L1-03` (P1)**: Fixed `EVAL_BENCHMARK_SEED` across training seeds; aggregator pairs strictly on `(seed, family_id)` before bootstrap/sign tests.
4. **`L1-04` (P1)**: Physical chunk offset `pos % chunk_size` used for Gate G2 boundary NLL binning.
5. **`L1-05` (P1)**: Retrieval-controlled F2 panel executed and reported separately from end-to-end F2.
6. **`L1-06` (P1)**: `--lr-total-updates` decouples cosine LR horizon from `--updates` early stop.
7. **`L1-07` (P1)**: `--hot-canary` marks `is_diagnostic_canary=True`, writes separate canary JSON, forecasts `planned_total_updates`, and aggregator excludes canaries from primary graduation gates.
8. **`stage_lm_data.py`**: Uses `huggingface_hub` + `pyarrow.parquet` (zero `datasets` dependency), cleans raw parquet shards after encoding, preserves `hf-mirror.com` fallback, fits tokenizer strictly on train docs, zero dummy fallback.

**Output Format**:
- `VERDICT: PASS_P0_ZERO` or `VERDICT: FAIL_P0_OPEN`
- Compact table: `Item | Status (CLOSED/OPEN) | Evidence (File:Line)`
- Any newly introduced regression P0/P1 in the diff (or `NONE`).
