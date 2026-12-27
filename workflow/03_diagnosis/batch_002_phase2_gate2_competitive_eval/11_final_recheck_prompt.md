# Tier-L Final Read-Only Confirmation Audit — Batch 002 (Phase II Gate 2 Pre-Pilot Gate)

You are an independent, adversarial **read-only** forensic auditor (`gpt-6.3-astra @ ultra`, fresh clean session) verifying whether Batch 002 Cycle-2 closed the ONLY two remaining findings (`P0-02` and `P1-02`) from `workflow/03_diagnosis/batch_002_phase2_gate2_competitive_eval/08_codex_recheck.md` without introducing any regression, leakage, or hidden shortcut.

**Language Requirement**: Write your entire audit report strictly in **English**.
**Sandbox**: `read-only` (do NOT modify any repository files; you may run `/usr/bin/python3` checks and `pytest`).

## 1. Context & Locked Spec
- Repo: `/home/erzhu419/mine_code/MEIS` on branch `meis-v2-concentric-kv` (`HEAD = 25597d1`, Batch 001 Gate 0 & Phase I Gate 1 passed).
- Locked spec: `md/MEIS_v2_1_remapkv_plan.md` and `workflow/ROADMAP.md`.
- Prior audits & Cycle-2 fix report:
  - `workflow/03_diagnosis/batch_002_phase2_gate2_competitive_eval/08_codex_recheck.md` (identified ONLY `P0-02` and `P1-02` remaining; closed the other 6 findings).
  - `workflow/03_diagnosis/batch_002_phase2_gate2_competitive_eval/10_cycle2_fix_report.md`.
- Target files to audit:
  - `remapkv/phase2_benchmark.py`
  - `remapkv/phase2_models.py`
  - `remapkv/phase2_experiment.py`
  - `remapkv/tests/test_phase2.py`
  - `remapkv/runs/phase2_gate2/short_learning_check_512_A2-A3-A4-A7.json`
  - `remapkv/runs/phase2_gate2/smoke_standard_revision_route_only_4096.json`
  - `remapkv/runs/phase2_gate2/smoke_residual_contention_route_only_4096.json`

## 2. Required Independent Verification Checks

1. **Adversarial P0-02 Re-Attack (Benchmark Shortcuts)**:
   - Independently write and run Python modality-blind attacks against `generate_batch` across `single_alias_flip`, `modality_only_counterfactual`, `global_rule_compatible`, `global_rule_incompatible_perm`, `global_rule_plus_local_churn`, `object_only`, and `lexical_distractor` at `seq_len=4096` and `seq_len=16384` (both `standard_revision` and `residual_contention`).
   - Test:
     - Rule-owner `RULE_OPEN` counts, positions, and clause body symmetry across control vs. revision worlds (verify the previous `95.31%` blind count attack is completely dead).
     - Matching-subject clause position solvers (first, middle, lower-middle, penultimate, last, random matching clause) and destination frequency / recency solvers (verify primary paired `<= 5%`, revision `<= 15%`, modality-only paired `<= 5%`).
     - Any novel modality-blind structural cue you can discover (e.g., clause timestamps, total valid/invalid counts, relative ordering of non-binding clauses, filler distributions, archive page indices).

2. **Adversarial P1-02 Re-Attack (Short Learning Control & Competitive Protocol Isolation)**:
   - Independently attack `short_control_batch` on held-out unstratified pairs (`eval_pairs=128`) with lookup/frequency/position/modality-only heuristics (verify the previous `128/128` `(query_alias, final_XOR)` shortcut is dead and paired accuracy is near chance).
   - Inspect `_short_binding_losses`, `short_learning_check`, `short_metrics`, and `remapkv/runs/phase2_gate2/short_learning_check_512_A2-A3-A4-A7.json`:
     - Verify held-out validation uses raw tokens, hard `K=1` single-page routing, zero oracle, and zero test-time supervision.
     - Verify `aux_supervision="short_binding"` is strictly forbidden for `--pilot` and `--confirm` competitive runs.
     - Verify all 4 serial arms (`A2`, `A3`, `A4`, `A7`) exceeded `70%` paired 32-bit exact accuracy in the saved CUDA ledger and confirm the JSON is complete and internally consistent.
   - **Important Scientific Sanity Check (distinguish P0 blocker vs. empirical pilot observation)**: Inspect the competitive `train()` loop (`remapkv/phase2_experiment.py`) for any actual bug (label leakage, gradient detachment, broken routing loss, wrong masking, or missing step updates) that would invalidate a live 4K pilot under `route_only` or `route_plus_event`.

3. **Zero-Regression & Integrity Verification**:
   - Run `/usr/bin/python3 -m pytest remapkv/tests/ -q` and report exact pass/fail/skip counts.
   - Verify zero modifications to Batch 001 committed files (`git diff 25597d1 -- remapkv/__init__.py remapkv/core.py remapkv/benchmark.py remapkv/phase1_experiment.py remapkv/tests/test_gate0_math.py remapkv/tests/test_benchmark_phase1.py`) and zero modifications to frozen MEIS v1 files (`git status --short`).
   - Spot-check that the 6 previously closed findings (`P0-01` payload-swap routing invariance, `P0-03` historical-only KV swap + controls, `P1-01` 4K/16K gradient parity, `P1-03` `L-1` cached prefill, `P1-04` 5-seed confirmation gate, `P1-05` all 15 stress slices + Mode S) remain intact and that the regenerated CUDA smoke JSONs are valid (`complete`/non-NaN, `gate2.status == "HOLD"`).

## 3. Output Format
Return a crisp, evidence-backed Markdown report with:
1. **Verdict Header**: `PASS` or `FAIL`, exact counts `P0 = <N> · P1 = <M>`, and explicit boolean `authorize_live_multi_seed_pilot: true | false`.
2. **P0-02 Independent Attack Table** (exact numbers you ran).
3. **P1-02 Independent Attack & Isolation Table** (exact numbers you ran).
4. **Competitive `train()` Protocol Audit & Integrity Table** (pytest count, git integrity, smoke JSON sanity).
5. **Open Blockers (if any)** with exact `file:line` and concrete evidence. Do NOT invent off-roadmap pedantry or P2 style nitpicks as P0/P1 blockers.
