# Tier-L Read-Only Audit — Turn-5 Pre-Pilot Harness Upgrades (`P0-PILOT-01`, `P0-CONFIRM-01`, Mechanistic Diagnostics & Trained-Checkpoint Triton Parity)

**Response Language**: Respond strictly in English.
**Mode**: `read-only` forensic code & verification audit (do NOT modify files).

## Scope
Inspect ALL uncommitted changes relative to `HEAD` (`6c9a17b`):
- `remapkv/phase2_models.py`
- `remapkv/phase2_experiment.py`
- `remapkv/triton_scans.py`
- `remapkv/scripts/build_pilot_manifest.py`
- `remapkv/tests/test_triton_and_sharding.py`

## Checklist
1. **Frozen & Anti-Drift Guard**: Confirm zero diff in frozen MEIS v1 dirs, `remapkv/phase2_benchmark.py` (SHA-256 `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`), frozen test files (`test_gate0_math.py`, `test_benchmark_phase1.py`, `test_phase2.py`), Triton kernel math (`allow_tf32=False` 40/40), `decode_step`, and `profile_decode`.
2. **`P0-PILOT-01` Closure**: Verify `run_arm()` + checkpoint/resume cleanly persist `dev_panel` (with fixed disjoint `dev` seed), `plateau` (`passed` at `<2 pp` & `strict_1pp_passed` at `<1 pp`), `initial_state_sha256`, `nuisance_write_mass_per_seq`, and `scan_backend` (including fallback telemetry), while preserving production `paired_outcomes`.
3. **`P0-CONFIRM-01` + `P0-A/P0-B` Closure**: Verify `gate2()` / `merge_shards()` / `load_prior()` reject `residual_contention` runs with `min_local < 0.90` or `eta != 1` or missing C1B with `HOLD_INVALID_CONTENTION`, reject diagnostic runs (`isolate_local_qkv` / `centered_va_loss`) from confirmation, enforce Fréchet bounds `max(0, p_c+p_r-1) <= p_paired <= min(p_c, p_r)` and mandatory collateral marginals in `_validate_primary(check_marginals=True)`, and verify all 6 arms (`A0, A1, A2, A3, A4, A7`) in Stage C1B `step0_transfer`.
4. **Mechanistic Controls (`--local-lr-scale`, `--isolate-local-qkv`, `--centered-va-loss`)**: Verify exact LR group decoupling, exact `A3` local QKV isolation ($z_0 = N(F(x))$ for local QKV, $z_\delta$ for remote Q/archive/residual), clean centered $L_{VA}$ displacement (`F_Q(x+\delta) - F_Q(x)`), and zero effect on default runs.
5. **Manifest & Scheduler Readiness**: Verify Turn-5 36-job 3-seed 4K pilot manifest (`seeds 11,12,13`, `steps 3000`, `B=4`, `A0,A1,A2,A3,A4,A7`) and 4-cell `B1..B4` ablation manifest have unique destinations and valid `scheduler.py submit-jsonl` specs.

End strictly with `P0_COUNT: <N>`, `P1_COUNT: <M>`, and `VERDICT: PASS` (if `P0_COUNT == 0`) or `VERDICT: FAIL`.
