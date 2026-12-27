# Tier-L Read-Only Forensic Audit — Batch 001 (`remapkv/` Stage-1 Gate 0 & Phase I)

Please respond entirely in **English**. You are running in **`read-only` sandbox** as an independent forensic auditor (fresh session). Do NOT modify any files.

## Audit Scope
Inspect ALL files under `/home/erzhu419/mine_code/MEIS/remapkv/` (`core.py`, `benchmark.py`, `phase1_experiment.py`, `tests/test_gate0_math.py`, `tests/test_benchmark_phase1.py`, `runs/phase1_gate1/gate1_S_full.json`) against:
- Locked spec: `/home/erzhu419/mine_code/MEIS/md/MEIS_v2_1_remapkv_plan.md`
- North star: `/home/erzhu419/mine_code/MEIS/workflow/ROADMAP.md`

## Mandatory Forensic Checks
1. **Plan Fidelity & Anti-Drift**:
   - Verify EVERY mathematical formula in `remapkv/core.py` against v2.1.1 (exact signed norm, Full Gram Cholesky support returning `0.0` at `k=0`, guarded empty-prediction `delta=0`, deadzone gate without positive min-activity budget, Mode S vs. Mode W upper-triangular zero-gate-safe WY, Frobenius bound, ExactResidualSimulator, NoPE same-score-space router, InfoNCE restored-target negative masking, single-write `Delta_m(q)`).
   - Verify ZERO HOLD items (2nd shell, Quest, 4-branch fusion, fetch-skipping, Option B Frobenius score) were smuggled in, and ZERO frozen MEIS v1 files were modified.
2. **Anti-Cheating, Leakage & Shortcut Audit (CRITICAL!)**:
   - Check `benchmark.py` and `phase1_experiment.py` line-by-line for ANY payload leakage, gold-ID leakage, label spoiler, or vacuous intervention!
   - **Explicitly evaluate the identity initialization (`W_a = [I, I]/sqrt(2)`, `W_b = I`, `P_Q = I`, `gamma = 12*sqrt(d)`) and 2-bit `AdmissionHead.features` (`statement`, `qualified`) in `phase1_experiment.py`**: Does `ReMapKV` pass Gate 1 ALREADY at step 0 before gradient descent, or is genuine learning occurring? Classify severity (P0 vs P1) and state the exact fix needed before calling Phase I truly learned (e.g., random initialization + removing hardcoded `statement`/`qualified` decomposition in favor of raw learned context embeddings!).
   - Check `_mode_s_spans` optimization in `phase1_experiment.py`: is it mathematically equivalent to the dense token loop in all cases, or does it have any edge-case divergence or cheating shortcut?
   - Check `two_hop_chain` (`inputs.two_hop` boolean flag passed to `model.transport`), `global_rule_compatible`, and `global_rule_incompatible_perm`: is passing `inputs.two_hop` legitimate under Phase I or a shortcut? Does `global_rule_incompatible_perm` genuinely test the rank-1 boundary?
   - Check `interchange()` and `primary_metrics()`: verify `D_target`, `D_collateral`, `overwrite_margin`, `distractor_zero_fraction`, and `gate1_pass` calculations have ZERO ledger mismatch vs. `gate1_S_full.json`.
3. **Concrete Verdict & Issue List**:
   - Output a crisp JSON/Markdown verdict: `PASS`, `CONDITIONAL_PASS`, or `FAIL`, listing concrete `P0` (must fix now before Phase II), `P1` (should fix/tighten), and `P2` (minor) issues with exact `file:line` citations. Stay strictly scoped to code/math/data ground truth (do not redesign high-level strategy).
