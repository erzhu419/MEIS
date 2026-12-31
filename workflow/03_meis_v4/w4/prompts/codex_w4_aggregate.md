# Codex Harness Prompt — Wave 4 Worker 7: Statistical Reducer & Gate Verifier (`aggregate_wave4.py`)

Respond strictly in **English**.

## Goal
Implement:
1. `workflow/03_meis_v4/w4/aggregate_wave4.py`: Wave 4 statistical reducer, trace joiner, 10,000-draw paired bootstrap CI engine, and automated gate evaluator per `MEIS_v4_Wave4_dispatch.md`, emitting `01_wave4_scoreboard.md` and `01_wave4_summary.json`.
2. `tests/v4/w4/test_w4_aggregate.py`: CPU unit tests on synthetic Wave 4 JSON results across Paths A, B, C, and T6.

## Strict File Whitelist (DO NOT modify anything else!)
Create ONLY:
1. `workflow/03_meis_v4/w4/aggregate_wave4.py`
2. `tests/v4/w4/test_w4_aggregate.py`

**FORBIDDEN**: Do NOT touch any file outside those 2 paths.

## Exact Requirements

### 1. `workflow/03_meis_v4/w4/aggregate_wave4.py`
- Scans a configurable `--results-dir` (default `workflow/03_meis_v4/w4/results/`) containing per-run JSON outputs from `run_path_a.py`, `run_path_b.py`, `run_path_c.py`, and `t6_read_probe.py`.
- Validates every float is finite (`assert_finite_json` / `math.isfinite`), counts `statuses`, flags any missing/non-ok rows explicitly (never silently drops failed rows or assigns numeric scores to unsupported rows!).
- **10,000-draw paired bootstrap CIs** (deterministic seed, default `n_boot=10000`):
  - Cluster unit = `pair_id` for R6, `question_id` for KU, `exp_id` (plus book sensitivity grouped by `book_idx`) for NoLiMa.
  - Reports `mean_diff`, `ci_lo`, `ci_hi`, `n_clusters`, `net_fixes`, `net_regressions`, and raw counts (`k/n`) on small cohorts.
- **Automated Wave 4 Gate Checks** (reporting `PASS` / `FAIL` / `HOLD` / `INCOMPLETE` verbatim with observed numbers & thresholds — never hiding failures!):
  - **Path A (Retrieval)**: `hit@64 >= 75%` (rerank trigger), `hit@16 >= 60%`, `full_needle_coverage@16 >= 50%`, `contains_ci >= 10%`, `KU 16K net loss <= 2/78`, `16K median ingest <= 160 ms`, `route <= 33 ms`, semantic gain `> 3 pp` over shuffled control. Also separates KU by `evidence_cohort` (`complete`/`partial`/`absent`) and reports `split_kind` verbatim (`placement_replication` vs semantic holdout).
  - **Path B (Binding under load)**: fixed-grammar `K=1` (`>= 95%` correct page, `>= 90%` both-world, `<= 1%` stale copy, `<= 5%` swapped live state, `0` stateless both-world, `0` payload-perm changes); held-out wording & `N=512` (`>= 80%` correct link, `<= 10 pp` drop from `N=128` to `N=512` at 262K).
  - **Path C (Geometry & Seam Placebos)**: `Gsafe` vs `D` and vs both equal-slack placebos (`>= 3 pp`, positive paired lower CI bound at 16K, consistent direction at 64K); flags seam explanation retired if placebo within `1 pp`.
  - **Path C (Serving Frontier)**: cold TTFT speedup `>= 3×`, cold 32-tok speedup `>= 1.5×` vs Full KV at supported lengths, quality loss `<= 2 pp`, lower p95 cold TTFT; suppresses p95 when `p95_suppressed=True` (`n=8` 262K heavy-hitter); shows `Q=1, 8, 32` amortization and full byte table.
  - **Path C (3B `suffix_18` optional)**: `>= 99%` item, `>= 98%` both-world, `>= 15%` lower amortized latency at `Q=8`.
  - **T6 Read Probe**: `write_key_read` `>= +5 pp` over both `native` and `shuffled_write_key`, collateral drop `<= 1 pp`.
- CLI flags: `--results-dir`, `--out-md`, `--out-json`, `--n-boot 10000`, `--seed 401`, `--dry-run`.

### 2. `tests/v4/w4/test_w4_aggregate.py`
Test:
- 10,000-draw paired bootstrap determinism, cluster grouping, `net_fixes`/`net_regressions`.
- NaN/Inf rejection.
- Gate pass/fail/incomplete logic for Paths A, B, C, and T6 on tiny synthetic JSON fixtures in `tmp_path`.
- End-to-end CLI writing valid Markdown scoreboard + finite JSON summary.

## Verification
Run: `pytest -q tests/v4/w4/test_w4_aggregate.py`
Check `git status --short` (ONLY the 2 whitelisted files).
