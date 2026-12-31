# Neon Surgical Harness Prompt — Track 4 Cycle-1 P0/P1 Fixes

Respond strictly in **English**.

Read `workflow/03_meis_v4/reports/02_tierL_wave2_audit.md` for full exact file:line citations before editing.

## Strict File Whitelist (ZERO Edits Outside This List!)
- `hegelkv/v4/track4_quotient_fiber.py`
- `hegelkv/v4/run_track4.py`
- `hegelkv/tests/test_v4_track4.py`
- `workflow/03_meis_v4/reports/fix_t4_cycle1_report.md`

**FORBIDDEN**: Do NOT touch `remapkv/`, `paper*/`, `phase*/`, `hegelkv/interface.py`, `hegelkv/__init__.py`, `hegelkv/modules/`, `hegelkv/quotient/`, `hegelkv/sota_bench/`, `hegelkv/executor.py`, `hegelkv/train_eval.py`, `hegelkv/r6_qwen_adapter.py`, or any other Track file.

## Required Fixes
1. **P0 — Duplicate physical paths corrupt `argmax_switch_rate`**:
   - After `fits`, retain the highest feasible non-STOP score per `(request, physical target node id)`, breaking ties by original path order.
   - Use that deduplicated physical-target mask for class reduction (`scatter_max`), `argmax_switch_rate`, and the reference top-B counters.
   - Preserve original slot indices, training supervision, and pre-pruning width accounting.
   - Add a deterministic unit test reproducing the R4 seed 5 / 4096 and seed 4 / 16384 cases (including same-target EDGE-vs-CHILD offers) proving zero false same-target switches.
2. **P1 — Sham weight reciprocity**:
   - In `t4_contract_sham`, apply the exact row/level/degree-local permutation to weight rows and edge parameters as well (not class IDs alone).
   - Add a unit test asserting weighted reciprocity (`weight[u->v] == weight[v->u]`) plus class-size histogram equality, reciprocity, and transitivity on R3 OOD-512.
3. **Add `t4_contract_off_matched` arm** (Turn-9 recommendation):
   - Identical geometry, aligned initialization, and numerical path as `t4_contract_only`, with contraction disabled (`set_quotient_off(True)` or contraction bypass), so contraction is isolated cleanly from `t4_glued_baseline`.
   - Expose in `run_track4.py` and cover in smoke tests.
4. **P2 — `test_protected_paths` guard**:
   - Keep the full frozen-path guard against `744ff24`.
   - Restrict any auxiliary sibling check strictly to Wave 1 files (do NOT fail on sibling Wave 2 files under `hegelkv/v4/`).
   - Skip gracefully (`pytest.skip`) when `.git` is unavailable (e.g., remote tarball test directory).

## Verification & Delivery
1. Run `python3 -m pytest -q hegelkv/tests/test_v4_track4.py` (CPU; 100% pass).
2. Run quick 2-step smoke CLI for `--arm t4_contract_off_matched` and `--arm t4_contract_fiber_portal` on `--regime r4 --device cpu`, verifying valid JSON, zero NaNs, and `ovr == 0.0`.
3. Write `workflow/03_meis_v4/reports/fix_t4_cycle1_report.md`.
4. Commit cleanly on `v4/track4-quotient-fiber` (single English commit, NO checkpoints/logs). Do NOT push or merge.
