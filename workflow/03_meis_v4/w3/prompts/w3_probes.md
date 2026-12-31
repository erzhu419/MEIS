# MEIS v4 Wave 3 · Worker `w3_probes` (Track 8C · Bounded T5 & T6 Probes)

Please work and respond strictly in **English**.

## Mission
Implement Wave 3 Track 8C — two tightly bounded falsification probes (5% total compute budget), per `workflow/03_meis_v4/attachments/MEIS_v4_wave3_dispatch.md` (§8C):
1. **Track 5 Probe**: two-stored-reflector zero-training analytical control + analytical-init falsification (`h4_frozen_analytic`, `h4_random_gains`, `h4_indep_ortho_random_gains`).
2. **Track 6 Probe**: native R2 slow-memory gain bottleneck (`0.15` vs `1.0` vs `persistence_off` with frozen identical gate outputs!) + `three_match_only` vs full Page/CUSUM diagnostic.

Inspect (read-only!) `hegelkv/v4/track5_multihead_metric.py`, `hegelkv/v4/run_track5.py`, `hegelkv/v4/track6_m3_revival.py`, `hegelkv/v4/run_track6.py`, and `hegelkv/executor.py` (around lines 424–434 for the `0.15` native slow-memory gain!).

## Exclusive File Ownership (DO NOT edit any other files!)
Create ONLY:
1. `hegelkv/v4/w3/probes_t5_t6.py`
2. `hegelkv/v4/w3/run_t8c_probes.py`
3. `hegelkv/tests/test_w3_probes.py`
4. `workflow/03_meis_v4/w3/report_probes.md`

## Hard Boundaries
- ZERO edits to `remapkv/`, `paper*/`, `phase*/`, `hegelkv/{interface.py,__init__.py,modules/,quotient/,sota_bench/,executor.py,train_eval.py,r6_qwen_adapter.py}`, existing `hegelkv/v4/*.py`, or `hegelkv/v4/w3/{__init__.py,contracts.py}`.
- Verify `git diff --name-only 744ff24 -- remapkv paper* phase* hegelkv/interface.py hegelkv/__init__.py hegelkv/modules hegelkv/quotient hegelkv/sota_bench hegelkv/executor.py hegelkv/train_eval.py hegelkv/r6_qwen_adapter.py` is empty before committing.
- Never monkey-patch frozen globals.

## Exact Requirements

### 1. `hegelkv/v4/w3/probes_t5_t6.py`
- **Track 5 Probe (`TwoStoredReflector` + H4 Init Ablations)**:
  - `TwoStoredReflector`: zero-training analytical control storing up to 2 observed admitted rebinding directions `D = [new_1 - old_1, new_2 - old_2]` strictly from admitted past events preceding the read (no gold labels/future peeks!). Applies `T = I - 2 D (D^T D)^+ D^T` (using robust `torch.linalg.pinv` handling rank 0/1/2 cleanly!) to the raw semantic query while retaining the same causal binding channel. Verify rank <= 2!
  - H4 initialization-falsification builders wrapping/reusing `track5_multihead_metric.py` models:
    - `h4_frozen_analytic`: analytic geometry frozen, admission-only training.
    - `h4_random_gains`: analytic geometry retained, random nonzero gain init (no analytic gain preset!).
    - `h4_indep_ortho_random_gains`: **independently initialized orthogonal maps per head** (distinct seeds, NOT shared QR seed!) + nonzero random gains.
  - Diagnostics: rebind activation count, per-head semantic gradient norms, pre-clip rank, retained inverse rotations, typed masks.
- **Track 6 Probe (Native R2 Slow-Gain & Three-Match Intervention)**:
  - Clean local wrapper reproducing the native R2 update with configurable `slow_gain` (`0.0` = persistence off, `0.15` = inherited baseline, `1.0` = full-strength single commit) **without** modifying `hegelkv/executor.py`!
  - **Frozen-gate replay**: for the `0.15` vs `1.0` comparison, capture exact gate outputs (`alpha`, `pending`, `match`) from the `0.15` pass and feed the **identical frozen gates** into the `1.0` pass! For `persistence_off`, recompute gate cleanly.
  - **Three-match-only vs full Page/CUSUM**: isolated comparison on weak triples, interleaved addresses, and spikes.
  - Diagnostics: slow memory projection on write key (`M_slow k_write`) and query (`M_slow q`), BBB new-minus-old margins and actual answer flips (specifically tracking indices 6 and 7), BAB collateral flips, correlated-support ranking.

### 2. `hegelkv/v4/w3/run_t8c_probes.py`
- Clean CLI: `--probe {t5_two_reflector, t5_h4_frozen_analytic, t5_h4_random_gains, t5_h4_indep_ortho_random_gains, t6_native_slow_gain, t6_three_match_vs_cusum}`, `--steps`, `--batch-size`, `--eval-pairs`, `--eval-episodes`, `--eval-lens`, `--seed 401`, `--device`, `--output-json`.
- Note: `t6_native_slow_gain` trains a 300-step (configurable `--steps` for fast tests!) native checkpoint ONCE and then evaluates ALL 3 interventions (`off`, `0.15`, `1.0`) on that exact frozen checkpoint and identical input tapes!
- Validate output with `assert_finite_json`.

### 3. Tests (`hegelkv/tests/test_w3_probes.py`)
Must pass 100% on CPU:
- `TwoStoredReflector` rank `<= 2`, exact transposition on both 1-rule (`Cond 10b`) and disjoint orthogonal 2-rule (`multi_transposition_2rule`), zero correction when no admitted rebind precedes the read, causal invariance to poisoned future/supervision fields.
- `h4_indep_ortho_random_gains` has genuinely distinct per-head orthogonal projections (verified non-identical pairwise matrices) and nonzero semantic gradients.
- `t6_native_slow_gain` verifies identical frozen gate tensors between `0.15` and `1.0` passes, verifies `||M_slow k_write||` grows strictly faster under `1.0` than `0.15` on BBB commits, and verifies `0.0` leaves slow memory strictly unchanged.
- `three_match_only` vs `full_cusum` diagnostic runs cleanly on weak triples / interleaved / spike fixtures.
- Fast CPU CLI smoke for both T5 and T6 probes producing valid finite JSON.

## Completion
1. Run `python3 -m pytest -q hegelkv/tests/test_w3_probes.py` and confirm 100% PASS.
2. Verify protected paths `0 diff vs 744ff24`.
3. Write concise English summary to `workflow/03_meis_v4/w3/report_probes.md`.
4. Commit all owned files on your branch `w3/bounded-probes` (do NOT merge or push).
