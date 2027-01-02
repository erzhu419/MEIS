VERDICT: P0_FOUND

| Severity | File:line | Concrete trigger / impact | Minimal fix |
|---|---|---|---|
| **P0** | `meis_v5/arms.py:413–421`, `tests/v5/test_week1b_v3.py:175–179` | M7 swaps keys between physical records. Rank-stratified evaluation independently sorts each twin, preserving key-to-page assignments and concealing cross-page target movement. The test explicitly checks the wrong invariant. | Generate one family-seeded physical partition balanced in both worlds. Reuse its indices and assert physical equality plus 4+4 rank counts. |
| **P1** | `meis_v5/arms.py:726–753` | After an F1 binding miss, exhaustive accuracy and margin use the gold binding. These diagnostics can overstate natural V3-A performance. | Preserve gold-binding supervision and compute evaluation diagnostics from the committed `conditional` query. |
| **P1** | `meis_v5/train_week1b_v3.py:145,196–200` | Resuming an interrupted step-64 evaluation advances directly to step 65, skipping G0/G1 and omitting `1.10 × E64` from canary repricing. | Retry the scheduled evaluation when the saved step differs from `last_dev_step`. |

**Verified correct by inspection:** exhaustive FP32 mathematics and sign enumeration, independent training shuffle, random-balanced M7 matching, relational attention, public-field penalties, revision denominators, dense abstention reporting, gate copying, telemetry, and ordinary resume RNG and forecast arithmetic. Frozen implementation paths remain unchanged.

The P0 specifically blocks the rank-stratified M7 diagnostic. No evidence of payload leakage or unintended gold-assisted natural selection was found.

Read-only static audit against `c1c4ec7`. No files modified, GPU jobs launched, or tests executed.