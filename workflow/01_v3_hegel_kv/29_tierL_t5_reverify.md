# Tier-L Re-Verification — Cycle 1

**All four prior P0 findings are resolved. No new P0 identified.**

Both requested frozen-boundary diffs returned empty output with exit status 0. All six whitelisted files were inspected and remained unchanged during verification.

## P0 findings

| ID | Result | Source evidence | Regression evidence |
|---|---|---|---|
| P0-1 | PASS | `open_domain_policy.py:107–125` handles nested weekday timestamps and preserves question spans. | `test_t5_open_domain.py:26–38` |
| P0-2 | PASS | `open_domain_policy.py:192–212,408–466` commits prose sequentially without future-marker lookahead. | `test_t5_open_domain.py:41–64,339–359` |
| P0-3 | PASS | `replay_engine.py:56–67,210,367–368` and `aggregate_t5_matrix.py:33–50,220–231` make historical metrics undefined unless exactly two evidence sessions exist, including after relabeling. | `test_t5_open_domain.py:67–109` |
| P0-4 | PASS | `aggregate_t5_matrix.py:333–346,361–386,510–523` requires independent role input and ≥10 finite paired margins using the same population for gain and power. | `test_t5_open_domain.py:112–153` |

## Secondary findings

| ID | Result | Evidence |
|---|---|---|
| P1-4 | PASS — Quest levels, page IDs and unit features hashed. | `sparse_qwen.py:167–191`; tests `271–296` |
| P1-5 | PASS — Failed R6 reports block aggregation and validity. | `aggregate_t5_matrix.py:419–435,461,526–529`; tests `156–169` |
| P1-6 | PASS — Oold caps its own budget, including zero remaining pages. | `replay_engine.py:75–80,403–415`; `aggregate_t5_matrix.py:119–136`; tests `299–318` |
| P2-1 | PASS — Changed slates explicitly reference S, including QD. | `replay_engine.py:168–172`; `aggregate_t5_matrix.py:700–710`; tests `416–419` |

## New P0 regression check

**PASS.** No syntax, crash, annotation leakage, NaN, replay/RoPE or budget regression identified.

- **16/16 regression tests passed** on the offline CPU reader.
- Additional attribution probes passed for 0, 1, 9 and 10 defined pairs, including `None`, NaN and ±Inf.
- Replay and RoPE remain consistent at `replay_engine.py:221–226,255–291` and `sparse_qwen.py:535–564,649–664`.

Independent role provenance remains an external assumption. Production CUDA execution was not performed.

VERDICT: PASS_P0_ZERO