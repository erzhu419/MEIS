# Final Tier-L Audit

**Verdict — `FAIL_P0_FOUND`**

The requested repairs are implemented, and all 32 tests pass. Independent synthetic verification nevertheless reproduced two remaining P0 failures. I cannot authorize the requested sign-off.

## 1. Integrity verification

| Frozen file | SHA-256 |
|---|---|
| `core.py` | PASS |
| `phase2_benchmark.py` | PASS |
| `rope_adapter.py` | PASS |
| `stage0a_benchmark.py` | PASS |
| `stage0a_runner.py` | PASS |

**5/5 exact digest matches** against the prior re-audit.

- `git diff --name-only -- remapkv` — empty
- `git diff --cached --name-only -- remapkv` — empty
- All four audited implementation and test files remain untracked, with unchanged hashes throughout this audit.

## 2. Closure assessment

| Finding | Status | Independent verification |
|---|---|---|
| P0-01 | **OPEN** | Inventory uniqueness, audit text checks, local manifest reconciliation and mandatory confirmation work. Noncurrent inventory substitution remains possible. |
| P0-02 | **OPEN** | Reported cache seeds, live implementation hashes and all 1,200 WY schedule entries are validated. Contradictory frozen training records still pass certification. |
| P1-02 | **CLOSED** | All 16 freshness mutations and 276 invalid-page mutations were rejected across 4K and 16K. |
| P1-06 | **PARTIAL** | The requested clamp, telemetry fields, Jensen bounds and reader aggregate checks work. Additional contradictory evidence remains admissible. |

## 3. Remaining blockers

### P0-01 — Noncurrent inventory substitution

Using serialized synthetic checkpoints and intercepting `_eval_panels` before document creation, I obtained these results.

| Mutation | Result |
|---|---|
| Duplicate seed inventory | Rejected |
| Incorrect current-seed WY digest | Rejected |
| Incorrect seed-95 WY digest with local path | Rejected |
| Incorrect seed-95 WY digest with omitted path and refreshed inventory checksum | **Dispatch reached** |
| Incorrect seed-95 WY digest with unavailable path | **Dispatch reached** |

The [confirmation loader](remapkv/regime2/kvbind_eval_gates.py#L266-L287) skips unavailable checkpoint paths. The [runner](remapkv/regime2/kvbind_runner.py#L1246-L1263) independently reconciles only the current seed.

The [prior re-audit's required repair](workflow/03_diagnosis/batch_006_r03_code/34_codex_tierL_reaudit_report.md#L47) therefore remains incomplete. An independently trusted confirmation identity or physical verification of all five inventories is required before sealed dispatch.

### P0-02 — Contradictory frozen training provenance

I exercised the actual freeze builder and full synthetic Stage D evaluation across 25,920 examples.

| Evidence | D1 | D2 | D3 |
|---|---|---|---|
| Valid baseline | PASS | PASS | PASS |
| Frozen training cache seeds and WY schedules zeroed, valid evaluation metadata supplied | **PASS** | **PASS** | **PASS** |
| Same invalid values present in evaluation metadata | FAIL | FAIL | FAIL |

The [freeze builder](remapkv/regime2/kvbind_eval_gates.py#L315-L358) accepts the contradictory training records. The [integrity checks](remapkv/regime2/kvbind_eval_gates.py#L984-L1031) validate the evaluation report without reconciling those observations against the frozen training history.

### P1-06 — Residual diagnostic inconsistencies

Full synthetic Stage C evaluation still passed with each of the following independent mutations.

- Gamma identically one alongside `D=10` and `R=exp(-10)`.
- A negative reader quartile count.
- Forced-gold generated tokens contradicting the identical cached natural decoder request, with reader summaries recomputed.

The explicitly requested reader summary checks work, including both `page_108` groups. Complete reconciliation remains insufficient.

## 4. Jensen and clamp verification

All four requested conditions at [lines 904–909](remapkv/regime2/kvbind_eval_gates.py#L904-L909) are implemented exactly and passed independent numerical boundary probes.

| Condition | Result |
|---|---|
| Minimum endpoint, absolute tolerance `1e-9` | PASS |
| Maximum endpoint, absolute tolerance `1e-9` | PASS |
| Median Jensen lower bound, tolerance `1e-12` | PASS |
| Mean Jensen lower bound, tolerance `1e-12` | PASS |
| Strict `init_bias` tolerance `1e-5` | PASS |

`sigmoid(9.5) = 0.9999251537724895`. Its distance from unity is approximately `7.48462e-5`. The initialization clamp correctly rejects gamma-one substitution.

## 5. Requested pytest execution

```bash
PYTHONDONTWRITEBYTECODE=1 pytest -v remapkv/tests/test_kvbind.py -o cache_dir=/tmp/pytest_final_audit
```

```text
collected 32 items
============================= 32 passed in 33.25s ==============================
```

Exit status `0`.

**No repository files were modified. No sealed test documents were generated or evaluated.** Additional forensic mutations were performed in memory using synthetic fixtures.

**Final disposition — `FAIL_P0_FOUND`.** Withhold commit and Stage C launch sign-off pending resolution of the two remaining P0 findings. Keep Stage D sealed.