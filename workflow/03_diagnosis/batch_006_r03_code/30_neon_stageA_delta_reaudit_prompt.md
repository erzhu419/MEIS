# Independent Read-Only Delta Re-Audit — Turn-11 Stage A (`P0-01` + `P1-01..P1-07` Closure)

Please respond strictly in **English**.

Verify that ALL 1 P0 and 7 P1 items from `workflow/03_diagnosis/batch_006_r03_code/28_codex_stageA_tierL_audit.md` are genuinely and completely resolved across:
- `remapkv/regime2/nope_router.py`
- `remapkv/regime2/nope_router_runner.py`
- `remapkv/tests/test_nope_router.py`

## Focused Delta Checks (Read-Only)
1. **`P0-01` (R2 Crossed-Update Shortcut)**: Verify `make_crossed_quartet` exchanges the two non-initial alternatives (`active = (3*i+1, 3*i+2)`, `rejected = (3*i+2, 3*i+1)`), verify the new adversarial shortcut test in `test_nope_router.py`, and confirm no remaining deterministic vault-only or order-only shortcut solves >50% of updated targets.
2. **`P1-01` (FP32 Correlated-Key GDN)**: Verify `exact_gdn_chunk_wy` passes the exact `D=C=64, k_t=v_t=e_0, G_0=64 e_0 e_0^T, alpha=0.9, d=sigmoid(9.5)` counterexample within tolerance on CPU & CUDA without introducing any gradient break or slowdown.
3. **`P1-02..P1-07`**: Verify informative exchange counts/rates, explicit `crossed_isolation_granularity`, separate `unrelated_ctrl/rev` in eval & val, `presentation_order_sha256`, `val_ce` + per-arm timing fields, and checkpoint reuse across `--eval-legacy` and 16K crossed transfer.
4. **Frozen File Integrity & Tests**: Verify all 5 frozen hashes (`core.py`, `phase2_benchmark.py`, `rope_adapter.py`, `stage0a_benchmark.py`, `stage0a_runner.py`) unchanged and run `pytest -q remapkv/tests/test_nope_router.py`.

Keep the report crisp and end with: `Verdict: PASS / FAIL`, `P0: <N>`, `P1: <N>`, `P2: <N>`.
