# Tier-L Read-Only Confirmation Recheck — Batch 001 (Post-Cycle-1 P0/P1 Remediation)

Please respond entirely in **English**. You are running in **`read-only` sandbox** (`--fresh`). Do NOT modify any files.

## Mission
Verify whether ALL previously flagged P0 findings (`P0-01`, `P0-02`, `P0-03`) and accepted P1/P2 findings (`P1-01`, `P1-03`, `P1-04`, `P1-05`, `P2-02`) from `workflow/03_diagnosis/batch_001_stage1_gate0_gate1_remapkv/02_codex_audit.md` are **genuinely closed** in the current `/home/erzhu419/mine_code/MEIS/remapkv/` code and `remapkv/runs/phase1_gate1/gate1_S_full.json` ledger, with ZERO newly introduced shortcuts, leakage, or regressions.

## Targeted Verification Checklist
1. **`P0-01` (Genuine Learning From Random Init)**: Confirm `W_a`, `W_b`, `P_Q`, `gamma` start randomly initialized (and dataset subspaces rotated), verify `step0_untrained` strictly FAILS Gate 1 (`~0.85%` target, `0%` paired/interchange) while `trained` passes ALL Gate 1 checks across all 3 seeds on identical held-out episodes, and confirm `analytic_init_control` is separate.
2. **`P0-02` (No Admission Label Spoiler)**: Inspect `benchmark.py`'s `utterance_features` and `AdmissionHead`'s 2-layer MLP; verify no single feature or hardcoded boolean formula leaks `event_label`, and check OOD template separation (`ood_aliases_templates`).
3. **`P0-03` & `P1-04` (Mixed-Batch Bitwise No-Op & Projection Consistency)**: Inspect `remapkv/core.py` and `remapkv/tests/test_gate0_math.py`; verify per-batch-element bitwise preservation of `-0.0` in mixed active/inactive batches across Mode S, Mode W, and sequential ref, consistent `frobenius_project` on zero-write chunks, and feedback-gradient + state-growth telemetry.
4. **`P1-01`, `P1-03`, `P1-05`, `P2-02`**: Verify `_mode_s_spans` boundary fallback + tests, distinct global-rule probes + within-world elementary-write rank-1 SVD, `gate1_initial_3seed_passed` vs `gate1_confirmed` separation, and `routing_logit_margin` ledger consistency.
5. **Anti-Drift & Frozen v1 Integrity**: Confirm zero HOLD components and zero modifications outside `remapkv/`.

Output a concise verification verdict (`PASS` / `FAIL`, exact `p0_count`, `p1_count`, and JSON summary) authorizing (or blocking) Phase II (`Batch 002`).
