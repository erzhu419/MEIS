# Independent Read-Only Tier-L Re-Audit — Confirm P0-01/P0-02 & P1-01..P1-06 Closure (`remapkv/regime2/kvbind_*`)

Respond strictly in English. You are an independent **read-only** forensic auditor (`gpt-6.3-astra @ ultra`). Do NOT modify any files.

## Mission
Re-audit `remapkv/regime2/kvbind_router.py`, `remapkv/regime2/kvbind_runner.py`, `remapkv/regime2/kvbind_eval_gates.py`, and `remapkv/tests/test_kvbind.py` specifically verifying closure of EVERY finding from the prior audit (`workflow/03_diagnosis/batch_006_r03_code/34_codex_tierL_audit_report.md`):
- **P0-01**: `--split test` strictly requires `--preset stageD_eval`, `--unlock-sealed-test`, AND a validated `--confirmation-manifest` containing all 35 final checkpoints (`seeds 91..95` × 7 primary arms), 5 copy readers, `implementation_sha256`, `frozen_files_sha256`, `model_weight_sha256`, passing Stage C summary, and `PASS_P0_ZERO` audit record — BEFORE generating a single `test` document. Test trying to bypass with `--preset custom --split test` or a tampered/incomplete confirmation manifest.
- **P0-02**: `kvbind_eval_gates.py` enforces COMPLETE `_ROUTER + _RECIPE + _FULL` settings, `training_settings == settings`, `cache_key` & `cache_key_sha256`, `model_weight_sha256`, independently recomputed `phase_namespace_seed` and every JSONL row's `seed` & `rebind_seed`. Test trying to slip an altered hyperparameter or zeroed/wrong seed through `evaluate()`.
- **P1-01**: Gate D3 superiority enforces comparative unrelated non-regression (`paired 95% LCB(a4_wy - leader) > -0.02` on both worlds & lengths) in addition to D1 floors.
- **P1-02**: Independent structural validation of 4-token answer lengths, fresh-answer disjointness, crossed 2×2 intervention topology, unchanged E2, and valid non-excluded remote page bounds.
- **P1-03**: `stageC_mech` pairs `("a4_wy", "a4_additive")` with identical `shared_init_sha256`, cache, order, reader, and eval panels.
- **P1-04**: `_gamma_stats` & `_distribution` use exact 64-bit sorted CPU order statistics (no `torch.quantile` `2^24` limit crash).
- **P1-05**: `_model_weight_sha256` hashes actual model weight files (`*.safetensors` / `pytorch_model*.bin`) and config/tokenizer files, bound into cache key, train manifest, and confirmation manifest.
- **P1-06**: `kvbind_eval_gates.py` enforces complete `a2_gdn` training decay history (`[50, 250, 500, 750, 1000, 1200]`), complete panel `gdn_decay_telemetry`, clamp semantics (`gamma=1` and `gamma=sigma(9.5)`), complete `reader_diagnostics` (4k + 16k + `page_108`), full finite `train` history, and explicit non-extinction `mean_alpha >= 0.0005`.
- **Frozen Assets & Tests**: Verify `git diff --name-only -- remapkv` is empty, 5/5 frozen file SHA-256 match, and run `pytest -v remapkv/tests/test_kvbind.py` (`PYTHONDONTWRITEBYTECODE=1`, `-o cache_dir=/tmp/pytest_reaudit_cache`).

## Output Format
1. **Verdict**: `PASS_P0_ZERO` or `FAIL_P0_FOUND`
2. **Closure Table** for P0-01, P0-02, P1-01..P1-06 (`CLOSED` / `OPEN` with exact `file:line`)
3. **Any Remaining P0 / P1 / P2 Findings**
4. **Verification Outputs**
