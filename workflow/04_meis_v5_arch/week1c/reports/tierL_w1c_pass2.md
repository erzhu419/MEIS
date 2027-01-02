## Tier-L Pass 2 — Diff-only verification

**No remaining P0 found. Three P1 gaps remain.** Reviewed against `0f4fc2e`, including the four untracked implementation and test files.

### Verification results

All source references below are relative to `meis_v5/`.

| Item | Status | Evidence |
|---|---|---|
| 1. BF16 directory routing | PASS | `train_week1c.py:198–202` enables BF16 exactly for A8/A9/A10. |
| 2. Confirmation text isolation | PASS | `train_week1c.py:179–193` separates probe offsets and rejects overlap, including the final target token. |
| 3. Confirmation horizon | PASS | `train_week1c.py:164–168` enforces equal horizons universally and 512 updates for non-tiny runs. |
| 4. Long-probe manifests | PASS | `eval_regime_s.py:616–632,736–744,759–776` emits all required fields and preserves probe statuses. |
| 5. Diagnostic guards and identity | **PARTIAL** | `week1c_diagnostics.py:57–58,629–655` checks checkpoint progress and emits both identity fields. Two gaps remain below. |
| 6a. Invalid confirmation exclusion | PASS | `aggregate_week1c.py:63–83,189–201` |
| 6b. Diagnostic manifest parity | PASS | `aggregate_week1c.py:86–115,206–211` includes `f2` → `f2_M4` mapping and exclusion. |
| 6c. Exact family-set equality | PASS | `aggregate_week1c.py:229–260` covers both recovery and paired comparisons. |
| 6d. Mandatory F1 shuffle evidence | PASS | `aggregate_week1c.py:438–448,460` requires matching IDs and non-null EM. |
| 6e. Frozen G4 criteria | PASS | `aggregate_week1c.py:464–484` retains M6/M7 as reporting evidence only. |
| 6f. External G6 ledger | PASS | `aggregate_week1c.py:349–355,408–417` prevents budget PASS without ledger evidence. |
| 7. Frozen boundaries | PASS | Zero tracked or untracked changes across every specified protected path. |

### Remaining P1 findings

- **Seed-only denominator guard.** `week1c_diagnostics.py:57–58,630` permits `--benchmark-seed 202705 --n-families 128` with the default train split and a complete checkpoint. Aggregation rejects that split, preventing confirmation contamination.
- **Budget-stop optimizer checkpoint.** `train_week1c.py:253–256,274–282,299–310` retains a `.opt.pt` without `budget_stop` when the cap is reached on update 512. `week1c_diagnostics.py:633–638` accepts that checkpoint.
- **Canary cost underestimation persists from Pass 1.** `train_week1c.py:192` and `week1c_diagnostics.py:98–99,372–373,577–587` still omit 512 deep-composition evaluation rows per arm and 3,072 diagnostic forwards per C4 run.

The three scoped regression-test files were reviewed. Verification was source-only. No files were modified, tests executed, or jobs submitted.

VERDICT: PASS_P0_ZERO