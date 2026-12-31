# Codex Surgical Fix Prompt — Wave 4 Tier-L Pass 1 (P0-01, P0-02 + High-Value P1s)

Respond strictly in **English**.

## Goal
Apply minimal, exact, surgical fixes for the 2 confirmed P0 blockers and 5 clean P1s from `workflow/03_meis_v4/w4/reports/tierL_w4_audit_pass1.md`.

## Strict File Whitelist (DO NOT modify anything else!)
You may edit ONLY these files:
1. `workflow/03_meis_v4/w4/aggregate_wave4.py`
2. `hegelkv/v4/w4/run_path_b.py`
3. `hegelkv/v4/w4/contracts.py`
4. `hegelkv/v4/w4/t6_read_probe.py`
5. `tests/v4/w4/test_w4_aggregate.py`
6. `tests/v4/w4/test_w4_path_b.py`
7. `tests/v4/w4/test_w4_contracts.py`
8. `tests/v4/w4/test_w4_t6_probe.py`

**FORBIDDEN**: Do NOT touch `remapkv/`, `paper*/`, `phase*/`, `hegelkv/v4/w3/`, or any other file.

## Exact Fixes Required

### 1. **P0-01** (`workflow/03_meis_v4/w4/aggregate_wave4.py`)
- In the Path B cohort summary (`aggregate_wave4.py:267–275`), reduce `both_world_exact` using the existing `both_worlds(valid)` helper so its raw numerator/denominator is counted **per pair** (`k/pairs`, e.g., `128`), matching the gate output verbatim (NOT `2*pairs`).
- Preserve world-level denominators for all other metrics (`live_hit`, `initial_hit`, `exact_4digit`, etc.). Incomplete pairs must remain unavailable (`None`).
- Add regression test in `tests/v4/w4/test_w4_aggregate.py` asserting cohort and gate outputs have identical pair denominators on a real multi-pair runner output.

### 2. **P0-02** (`hegelkv/v4/w4/run_path_b.py`)
- For `B1_masked_idf` ONLY (and the `K=16` filler ranking used by `B3`/`B4`/`B6`/`B7` via `B1`), strip literal digit-`4` numeric tokens/substrings (e.g. `"4-digit"` -> `"digit"`, or removing standalone/numeric `"4"` tokens from the B1 retrieval query text/IDs) BEFORE calling `store.score_idf` / `store.route_idf` so token ID `19` (`"4"`) does **NOT** appear in B1's scoring terms or normalizer denominator!
- **DO NOT** modify `B0_w3_idf` query or ANY reader input prompt!
- Add regression test in `tests/v4/w4/test_w4_path_b.py` using `remapkv.regime2.stage0a_benchmark.make_pair` verifying that B1's query token IDs contain ZERO digit-`4` tokens and produce identical normalized scores whether `"4"` is in the question or removed.

### 3. **P1-02** (`workflow/03_meis_v4/w4/aggregate_wave4.py`)
- Canonicalize NoLiMa bootstrap cluster IDs by stripping a trailing `"Inv"` suffix (`re.sub(r"Inv$", "", exp_id)`) so the 10 experiment IDs collapse to their 5 true experiment families for cluster bootstrap resampling, while preserving original `exp_id` for item-level pairing.
- Add unit test in `tests/v4/w4/test_w4_aggregate.py` verifying `n_clusters == 5` when all 10 `exp_id`s (`0401`, `0401Inv`, ...) are present.

### 4. **P1-04** (`hegelkv/v4/w4/run_path_b.py`)
- Condition `B2_record_random` on the actual number of record pages selected by `B3_public_binding` (for the same `(pair, world, k)` if `B3` is present; otherwise default `min(k, len(record_pages))`), filling the remaining `k - n_rec` slots deterministically from eligible non-record pages. Record `matched_record_count` in the row metrics.
- Add regression test in `tests/v4/w4/test_w4_path_b.py` verifying `B2` matches `B3`'s record-page count on both W3 retained (`K=16`) and held-out wording (`K=16`).

### 5. **P1-05** (`workflow/03_meis_v4/w4/aggregate_wave4.py`)
- Restrict the cold-system `native_full_kv` serving promotion gate strictly to supported lengths (`length <= 32768`, i.e., `16K`). Keep `64K` and `262K` long-context contrasts (`idf_Gsafe` vs `idf_D`, `sink_heavy_hitter_eviction`, `local_block_layer2_adapt`) reported cleanly in their own long-context section without causing the `16K` promotion gate to report `INCOMPLETE`.
- Add test in `tests/v4/w4/test_w4_aggregate.py`.

### 6. **P1-06** (`hegelkv/v4/w4/contracts.py` + `tests/v4/w4/test_w4_contracts.py`)
- In `load_ku_w4_items` for `policy="oldest_first"` (matching `hegelkv/v4/w3/run_t7.py:305–306`), use budget `seq_len - 128` ONLY when `seq_len == 32768`, and `seq_len` otherwise! Keep `newest_complete_chronological` clean and update the parity test in `test_w4_contracts.py` so it passes the **exact same `seq_len`** (no compensating `-128` hack).

### 7. **P1-08** (`hegelkv/v4/w4/t6_read_probe.py` + `tests/v4/w4/test_w4_t6_probe.py`)
- Add unique `run_id = uuid4().hex` to the T6 report JSON and write `--output-json` with exclusive creation `path.open("x", encoding="utf-8")` (failing closed with `FileExistsError` rather than overwriting).
- Add a unit test verifying overwrite fails with `FileExistsError`.

## Verification
Run:
`python3 -m pytest -q tests/v4/w4/ hegelkv/tests/test_w3_*.py`
`git diff --check`
Summarize exact edits and test results.
