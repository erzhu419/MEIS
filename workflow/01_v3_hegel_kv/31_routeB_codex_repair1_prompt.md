# Route-B Codex Cycle-1 Repair Harness (Fix 2 P0 + 5 P1 + 3 P2 from Tier-L Audit)

**Language requirement**: Write ALL code, docstrings, comments, tests, and your final summary strictly in **English**.

Read `workflow/01_v3_hegel_kv/31_tierL_routeB_audit.md` first. Fix EVERY finding below in **ONE clean surgical cycle**.

## STRICT FILE WHITELIST (Edit ONLY these 5 files!)
1. `hegelkv/sota_bench/synth_nl_gen.py`
2. `hegelkv/sota_bench/kvbind_nl.py`
3. `hegelkv/sota_bench/train_eval_kvbind_nl.py`
4. `hegelkv/sota_bench/diag_qwen3b_ceiling.py`
5. `hegelkv/tests/test_kvbind_nl.py`

**ZERO edits to any existing repository file!** (Do NOT touch `remapkv/`, `hegelkv/interface.py`, `hegelkv/__init__.py`, `hegelkv/modules/`, `hegelkv/r6_qwen_adapter.py`, `hegelkv/r6_kvbind_hier.py`, or any other file in `hegelkv/sota_bench/` or `hegelkv/tests/`.)

**DO NOT run CUDA/GPU commands locally.** Local `py_compile` + pure-CPU `pytest -q hegelkv/tests/test_kvbind_nl.py` only; Neon will run remote CUDA pytest on `jtl311linux` `CUDA_VISIBLE_DEVICES=1`.

---

## Required Fixes

### P0-1 (`train_eval_kvbind_nl.py`): `val_noop_exact_rate` measures the wrong gate
- Compute `val_noop_exact_rate` from the **eligible page-level** maximum stale probability (`max_p(stale_prob_page[p]) < act_thresh`, using the exact same `page_weights` aggregation and `eligible_page_ids` as deployment routing in `kvbind_nl.py`), NOT max unit probability!
- Also keep `val_unit_noop_rate` as a separate diagnostic field if helpful, and add an explicit check verifying zero deltas / empty exclusions / `activated=False` / `noop=True` on an inactive episode where unit prob > thresh but eligible page prob == 0.

### P0-2 (`train_eval_kvbind_nl.py`): `val_stale_fp_rate` excludes most negative units
- Compute `val_stale_fp_rate` over **ALL writable negative units** (`~labels` after writable filtering — the exact same writable population as AUROC and F1!).
- Report the previous conditional metric separately as `val_hard_negative_fp_rate` (negatives inside `non_update` episodes and explicitly designated hard-negative units).
- Update `act_thresh` tuning and `val_selection_score` to use the corrected global `val_stale_fp_rate` AND log `val_hard_negative_fp_rate` clearly in `val_history.json` and `summary.json`!

### P1-1 (`train_eval_kvbind_nl.py`, `diag_qwen3b_ceiling.py`): Add exact two-sided McNemar test
- Compute exact two-sided McNemar p-values for every paired contrast (`Fix/Loss/Net`) in both `train_eval_kvbind_nl.py` and `diag_qwen3b_ceiling.py`.
- Reuse the exact formula/helper from `hegelkv/sota_bench/aggregate_t5_matrix.py` (import it directly if clean and side-effect free, e.g. `from .aggregate_t5_matrix import _mcnemar` or replicate its exact `2 * sum(comb(n, i) for i in range(min(b, c)+1)) * 0.5**n` capped at `1.0`).

### P1-2 (`diag_qwen3b_ceiling.py`): Fix `Orole_replay_k16` historical chronology
- For `Orole_replay_k16` (clearly marked `evaluator_oracle=True`):
  - Recover chronological evidence sessions from evaluator-only `item.evidence_spans` (mapped to physical pages intersected with `state.eligible_page_ids`, deduplicated chronologically; handle `>= 3` evidence sessions cleanly!).
  - `current`: exclude all earlier evidence sessions (`sessions[:-1]`), preserve/prioritize latest (`sessions[-1]`) + SnapKV refill to `K` (or match short-pool semantics cleanly).
  - `previous`: target `sessions[-2]` when `>= 2` evidence sessions exist (exclude `sessions[-1]` and any sessions strictly older than `sessions[-2]` when disjoint; reserve top pages from `sessions[-2]` before SnapKV refill to `K`).
  - `initial`: target `sessions[0]` when `>= 2` evidence sessions exist (exclude `sessions[-1]` and intermediate sessions when disjoint; reserve top pages from `sessions[0]` before SnapKV refill to `K`).
  - `compare`: keep both-span anchors (`sessions[0]` / `sessions[-2]` and `sessions[-1]`) + SnapKV refill to `K`.
  - When `len(sessions) < 2`, fall back cleanly to standard SnapKV `K`.

### P1-3 (`kvbind_nl.py`, `train_eval_kvbind_nl.py`): `wy_current_only` role reporting & fair selection
- Separate `effective_role` (always `current` for `wy_current_only` during routing) from `aux_role_acc` (diagnostic unconstrained role head logits if still trained for loss parity).
- For `wy_current_only`, report `effective_role_acc` alongside `val_role_acc` (clearly distinguishing them in `summary.json` and `val_history.json`), and make sure checkpoint selection does not falsely reward `wy_current_only` for an ineffective role head — use `effective_role_acc` (or document/compute `val_selection_score` consistently using each variant's effective routing role!).

### P1-4 (`synth_nl_gen.py`, `train_eval_kvbind_nl.py`): Non-vacuous validation retrieval metric
- Keep backward compatibility for small CPU smoke tests (`max_seq_len` / `min_sessions` / `max_sessions` configurable), AND:
  - In `train_eval_kvbind_nl.py`, report `val_n_eligible_gt_k` and `val_page_latest_recall_at_k_nontrivial` / `val_page_role_recall_at_k_nontrivial` computed strictly over episodes where `len(eligible_pages) > K` (setting `None` if 0 such episodes, never reporting a vacuous `1.0`!).
  - When `--mode cache-features` is run with default real settings, ensure default `min_sessions`/`max_sessions` (e.g., `18..28`? Check token budget so episodes still fit comfortably under `max_seq_len=4096` and cache fast on `node007`!) OR add clean `--min-sessions` / `--max-sessions` CLI flags and make sure validation metric clearly flags if `n_eligible_gt_k == 0`. Let's actually use `--min-sessions` / `--max-sessions` CLI flags defaulting to values producing `> 16` eligible remote pages (`> 1536` tokens with `local_window=512, sink_pages=1`, e.g., `~2200–3500` tokens typical with `max_seq_len=4096`) ONLY when `tokenizer` is a real tokenizer (or keep configurable defaults in `train_eval_kvbind_nl.py` and keep fast defaults in `synth_nl_gen.py` unit tests).

### P1-5 (`kvbind_nl.py`, `diag_qwen3b_ceiling.py`): Numerical safeguards
- In `kvbind_nl.py`: wrap the exclusive triangular solve (`torch.linalg.solve_triangular` or equivalent) in `with torch.autocast(device_type=..., enabled=False):` with explicit `.float()` operands so CPU/CUDA BF16 autocast never crashes.
- In `diag_qwen3b_ceiling.py`: verify `torch.isfinite(logits).all()` on **EVERY** generated step / first logits across **ALL** reader arms (`full_kv`, `S`, `Q`, `Oold`, `Orole_replay_k16`, `oracle_page`, `b1_symtree`), raising `ValueError("non-finite logits")` immediately if any NaN/Inf appears!

### P2-1, P2-2, P2-3
- **P2-1 (`kvbind_nl.py`, `test_kvbind_nl.py`)**: Expose `M_prev` in returned snapshots alongside `M_live`/`M_init` and test `M_prev` future-perturbation causal invariance in `test_kvbind_nl.py`.
- **P2-2 (`kvbind_nl.py`)**: Add clear docstring note stating that `B_Tree` performs hierarchical score aggregation followed by exhaustive leaf top-K (distinct from frozen B1 beam pruning).
- **P2-3 (`diag_qwen3b_ceiling.py`)**: Match frozen `replay_engine.py:75-80` `Oold` short-pool semantics (`k_eff = min(k, len(keep))`, record `oold_short_pool = k_eff < k`, do NOT refill from blocked pages).

### Regression Tests (`hegelkv/tests/test_kvbind_nl.py`)
Add focused assertions (either extending existing 7 tests or adding 3–4 compact regression tests) covering:
- **P0-1**: episode with max unit stale prob > `act_thresh` but max eligible page stale prob == 0 -> `val_noop_exact_rate == 1.0`, zero deltas, `activated=False`, `noop=True`.
- **P0-2**: update episode with negative non-stale units -> `val_stale_fp_rate` uses all writable negatives while `val_hard_negative_fp_rate` isolates hard-neg/non-update negatives.
- **P1-1**: exact two-sided McNemar p-value matches known analytical binomial values.
- **P1-2**: 3-evidence-session KU item with monotonically increasing importance -> `current`, `previous`, `initial` in `Orole_replay_k16` reserve/select their distinct chronological target sessions (NOT identical blocking!).
- **P1-5**: CPU BF16 autocast forward/backward passes cleanly through `kvbind_nl.py`, and injected NaN logits raise `ValueError` in `diag_qwen3b_ceiling.py`.
- **P2-1**: `M_prev` snapshot causal invariance under future perturbation.

## Final Verification
- `python3 -m py_compile` on all 5 files.
- `pytest -q hegelkv/tests/test_kvbind_nl.py` on **CPU**.
- Confirm `git diff --stat HEAD -- .` is empty and only the 5 new untracked Route-B files changed.
- End with a concise English summary mapping each P0/P1/P2 ID to exact `file:line` fixes and test results.
