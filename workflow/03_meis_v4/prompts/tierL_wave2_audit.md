# Tier-L Pass-1 Read-Only Audit — MEIS v4 Wave 2 (Tracks 4, 5, 6)

Respond strictly in **English**.

## Scope & Threat Model
Audit the merged Wave 2 code on branch `meis-v4-deep-exploration` strictly under the **Scientific P0 Threat-Model Boundary**:
- **Files in scope**:
  - Track 4: `hegelkv/v4/track4_quotient_fiber.py`, `hegelkv/v4/run_track4.py`, `hegelkv/tests/test_v4_track4.py`
  - Track 5: `hegelkv/v4/track5_multihead_metric.py`, `hegelkv/v4/run_track5.py`, `hegelkv/tests/test_v4_track5.py`
  - Track 6: `hegelkv/v4/track6_m3_revival.py`, `hegelkv/v4/run_track6.py`, `hegelkv/tests/test_v4_track6.py`
  - Build reports: `workflow/03_meis_v4/reports/track{4,5,6}_build_report.md`
- **Blocking `P0` ONLY for real-runtime bugs, silent NaNs/wrong denominators, cheating/spoilers/label leakage, train/eval leakage, or inactive claimed mechanisms (`activation_count == 0`) reachable via real production code paths or real benchmark inputs.**
- **Do NOT invent synthetic on-disk JSON tampering, private-key forgery, or impossible payload probes** (mark any such observation `P2` max).

## Mandatory Forensic Checks
1. **Protected Boundary**: Confirm `git diff --name-only 744ff24 -- remapkv paper* phase* hegelkv/interface.py hegelkv/__init__.py hegelkv/modules hegelkv/quotient hegelkv/sota_bench hegelkv/executor.py hegelkv/train_eval.py hegelkv/r6_qwen_adapter.py` is empty.
2. **Track 4 (`track4_quotient_fiber.py`, `run_track4.py`)**:
   - Check order of operations: physical feasibility / masks / duplicate resolution BEFORE `scatter_max` class contraction? Are off-frontier class members scored (implicit lateral jump) without being logged/charged to routing width?
   - Check zero-output fiber gradient flow: does `f_u` receive nonzero gradients at step 1, or is there a dead zero-gradient trap?
   - Check `t4_contract_sham`: does it perform a true row/level isomorphism permutation preserving class-size histogram, reciprocity, and transitivity (with transported weights), or only independent peer rotation?
   - Check `t4_contract_fiber_portal`: is `ovr == 0.0` strictly enforced on vertical slots?
3. **Track 5 (`track5_multihead_metric.py`, `run_track5.py`)**:
   - Check for ANY label leakage (`gold_pages`, `archive.payloads`, `event_labels`, `template`, `context`) in model forward or initialization!
   - Inspect the analytically initialized swap geometry disclosed in `track5_build_report.md`: is it hardcoded to `remapkv.benchmark`'s `global_rule_incompatible_perm` frame, or does it generalize to unseen orthogonal rule frames? Check `probe_mix` / probe ordering sensitivity.
   - Check whether adding a single-head bilinear control (`t5_metric_tensor_h1`) or causal reflector control (`t5_causal_reflector`) is needed because Cond 10b admits a rank-1 bilinear reflection ($T(x) = x + r_1 - 2 d \frac{d^\top x}{\|d\|^2}$).
4. **Track 6 (`track6_m3_revival.py`, `run_track6.py`)**:
   - Check **observe-vs-commit separation**: when `alpha == 0` on an eligible (non-confirmed) observation, does `cusum_s` / pending evidence still update or get frozen? Does an incompatible intermediate observation (`BAB`) reset pending evidence?
   - Check `cond7_noise1000` for any shortcut / coordinate leak / label leak (`context`, `is_operative`), and verify whether `episode_false_commit_rate` (any false commit across 1,000 distractors) is reported.
   - Diagnose why native `R2` stayed at `6.25%–6.875%` (below `legacy 7.8125%`).
5. **Output Format**: Save a concise structured verdict (`VERDICT: PASS_P0_ZERO` or `VERDICT: FAIL_P0_OPEN`) with severity-tagged findings (`P0` / `P1` / `P2`), exact file:line citations, and concrete surgical fix guidance to `workflow/03_meis_v4/reports/02_tierL_wave2_audit.md` (no code edits — you are read-only!).
