## 1. Verdict

**`PASS_P0_ZERO`**

Both P0 blockers are closed. Four of five targeted P1 findings are closed. P1-04 remains partially unresolved.

**Tests:** 116/116 passed in 17.48 seconds across the four specified test files. Verification was restricted to the requested Cycle-1 diff against `3214209`. No repository files were modified.

## 2. Verification Table

Implementation paths are relative to `hegelkv/v4/w4/`, except `aggregate_wave4.py` under `workflow/03_meis_v4/w4/`. Tests are relative to `tests/v4/w4/`.

| ID | Status | Implementation evidence | Test and runtime evidence |
|---|---|---|---|
| P0-01 | **CLOSED** | `aggregate_wave4.py:273–276,435–439` uses identical `both_worlds(valid)` reduction for cohort and gate. | `test_w4_aggregate.py:204–226` confirms identical `k/2`, ordinary metrics `/4`, and unavailable incomplete pairs. |
| P0-02 | **CLOSED** | `run_path_b.py:182–189,234–238` removes digit-4 token IDs before masked scoring and reuses the sanitized ranking for fillers. B0 and reader inputs remain unchanged at `:167,326`. | `test_w4_path_b.py:345–383` verifies W3 parity, actual scoring inputs, normalized scores, filler ranking and original questions. |
| P1-02 | **CLOSED** | `aggregate_wave4.py:116–121,167,207–210` preserves original experiment IDs during matching and strips trailing `Inv` for bootstrap clustering. | `test_w4_aggregate.py:95–104` confirms 10 matched items, five clusters and CI `[0,0]`. |
| P1-04 | **OPEN** | `run_path_b.py:192–193,211–221` matches B3 budgets when jointly requested. The standalone B2 fallback at `:214–215` retains the original mismatch. | `test_w4_path_b.py:386–403` passes for joint execution. Independent standalone execution reproduced the mismatch below. |
| P1-05 | **CLOSED** | `aggregate_wave4.py:539,607–613,754–755,863–881` restricts native promotion to `length <= 32768` and separates long-context contrasts. | `test_w4_aggregate.py:277–306` confirms five separate long-context contrasts and unchanged promotion. Additional 32768 runtime check passed. |
| P1-06 | **CLOSED** | `contracts.py:489–494,573` implements the exact W3 oldest-first budget. | `test_w4_contracts.py:342–345,362–367` confirms budgets of 16384, 32640 and 65536, plus equal-budget W3 parity. |
| P1-08 | **CLOSED** | `t6_read_probe.py:211–212,252–253` generates a UUID4 run ID and creates output exclusively. | `test_w4_t6_probe.py:65–75` verifies distinct IDs, `FileExistsError` and unchanged original output bytes. |
| BOUNDARY | **CLOSED** | Protected mainline and quotient diff against `744ff24` is empty. Earlier-wave implementation diff against `2c5d2fd` is empty, following `tierL_w4_audit_pass1.md:28`. | Both protected-path `git diff --stat --exit-code` checks returned exit code 0. No changes outside Wave 4 since Pass 1. |

## 3. Remaining Runtime Finding

### P1-04 — Standalone B2 retains an unmatched record budget

Reproduced using the production route-only runner, tiny tokenizer, seed 511, 16384 tokens, pair 0, K=16, in both worlds.

| Panel | Standalone B2 records + fillers | Standalone B3 records + fillers | Joint B2 records + fillers |
|---|---:|---:|---:|
| W3 retained | 16 + 0 | 14 + 2 | 14 + 2 |
| Held-out wording | 16 + 0 | 2 + 14 | 2 + 14 |

`run_path_b.py:214–215` falls back to `min(k, len(pool))` when B3 is absent. Standalone B2 is accepted by the CLI at `run_path_b.py:49,71–75`.

**Minimal fix:** Compute the corresponding B3 selection internally whenever B2 is requested, including standalone execution. Add a regression asserting identical B2 budgets across joint and standalone runs.

**Final disposition — `PASS_P0_ZERO`.** No remaining P0 blocker. One reproducible P1 residual remains.