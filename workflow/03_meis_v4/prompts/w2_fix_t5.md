# Neon Surgical Harness Prompt — Track 5 Cycle-1 Upgrade (Rank-1 Reflector Controls + Multi-Transposition 2-Rule)

Respond strictly in **English**.

Read `workflow/03_meis_v4/reports/02_tierL_wave2_audit.md` for full exact file:line citations before editing.

## Strict File Whitelist (ZERO Edits Outside This List!)
- `hegelkv/v4/track5_multihead_metric.py`
- `hegelkv/v4/run_track5.py`
- `hegelkv/tests/test_v4_track5.py`
- `workflow/03_meis_v4/reports/fix_t5_cycle1_report.md`

**FORBIDDEN**: Do NOT touch `remapkv/`, `paper*/`, `phase*/`, `hegelkv/interface.py`, `hegelkv/__init__.py`, `hegelkv/modules/`, `hegelkv/quotient/`, `hegelkv/sota_bench/`, `hegelkv/executor.py`, `hegelkv/train_eval.py`, `hegelkv/r6_qwen_adapter.py`, or any other Track file.

## Required Upgrades & Fixes
1. **P1 — Rank-1 Reflection Controls (Tier-L + ChatGPT Web Turn 9)**:
   - Add **`t5_causal_reflector`**: learned binding reads + exact causal rank-1 Householder/reflection `-2 d (d^T x) / ||d||^2` built strictly from the latest admitted same-key symbol change `d = v_new - v_old` (skip correction when `d == 0`; zero gold access).
   - Add **`t5_metric_tensor_h1`**: 1-head trained **bilinear** metric tensor (same bilinear `q_raw` + `q_hat` architecture as `t5_metric_tensor_h4`/`h8`, with `H = 1`) so head count is tested cleanly against H4/H8!
   - Keep `t5_rank1_single_head`, `t5_multihead_add_h4`, `t5_metric_tensor_h4`, `t5_metric_tensor_h8`, `t5_metric_tensor_h4_diag` (7 arms total).
   - Drop `effective_metric_rank >= 1.9` as a hard pass criterion on single-rule Cond 10b (retain as diagnostic telemetry). Explicitly clarify the analytic `-2` gains initialization in `fix_t5_cycle1_report.md`.
2. **Genuine Multi-Transposition Slice (`multi_transposition_2rule`)**:
   - Construct a deterministic evaluation slice (purely inside `track5_multihead_metric.py` / `run_track5.py`, NO edits to `remapkv/`) where **two independent orthogonal rule aliases** are simultaneously swapped in opposite directions (`rule_A: r_A0 <-> r_A1` AND `rule_B: r_B0 <-> r_B1`, 4 target probes total) from two causal rule writes.
   - Equalize/randomize `probe_mix` nuisance weights independently of the required swap and permute probe ordering.
   - Add a unit test proving: (a) a single rank-1 reflector (`t5_causal_reflector` / single-write rank-1 reflection) cannot simultaneously invert two independent orthogonal transpositions (`4-probe exact <= 50%` or fails at least 1 rule pair), while (b) multi-head bilinear `t5_metric_tensor_h4` / `t5_metric_tensor_h8` solves ALL 4 probes (`100%`, `effective_metric_rank >= 2.0`).
   - Report `multi_transposition_2rule` alongside the 9 `remapkv` conditions in `run_track5.py` (10 conditions total; include `all_4_probes_exact` metric).
3. **P2 — `test_protected_paths_unchanged` guard**:
   - Keep the frozen-path guard against `744ff24`.
   - Restrict any auxiliary sibling check strictly to Wave 1 files (do NOT fail on sibling Wave 2 files under `hegelkv/v4/`).
   - Skip gracefully (`pytest.skip`) when `.git` is unavailable (remote tarball directory).

## Verification & Delivery
1. Run `python3 -m pytest -q hegelkv/tests/test_v4_track5.py` (CPU; 100% pass).
2. Run quick 2-step smoke CLI for `--arm t5_causal_reflector`, `--arm t5_metric_tensor_h1`, and `--arm t5_metric_tensor_h4` (`--steps 2 --eval-pairs 8 --seq-len 512 --num-pages 16 --device cpu`), verifying valid JSON with zero NaNs and exact `multi_transposition_2rule` output.
3. Write `workflow/03_meis_v4/reports/fix_t5_cycle1_report.md` with exact param counts for all 7 arms.
4. Commit cleanly on `v4/track5-multihead-metric` (single English commit, NO checkpoints/logs). Do NOT push or merge.
