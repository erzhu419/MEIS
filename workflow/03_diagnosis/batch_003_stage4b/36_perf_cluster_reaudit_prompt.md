# Tier-L P0 Closure Re-Audit — Triton 3.1.0 Fix + Editable Adjoints + Ledger/Scheduler Hardening

**Response Language**: Respond strictly in English.
**Mode**: `read-only` confirmation audit (do NOT modify files).

## Scope
Verify closure of EVERY P0 and accepted P1/P2 finding from `workflow/03_diagnosis/batch_003_stage4b/33_perf_cluster_audit_report.md` plus our live remote-GPU Triton 3.1.0 eval bug in:
- `remapkv/triton_scans.py`
- `remapkv/phase2_experiment.py`
- `remapkv/scripts/cluster_env.sh`
- `remapkv/scripts/build_pilot_manifest.py`
- `remapkv/tests/test_triton_and_sharding.py`

## Checklist
1. **P0-REMOTE (Triton 3.1.0 `TRAIN=False`)**: Confirm `dirty` loop-carried variable is gone from `_editable_fwd`; `inv` is computed once before the loop if `G0 != 0` and refreshed inside the active write branch (`if c + 1 < N:`).
2. **P0-1 + P1-2 (Frobenius projection forward/backward + `max_frob_norm <= 0`)**: Confirm exact radius equality (`norm >= RADIUS`), out-of-ball inactive projection matching `core.py:_finish_write`, bitwise `-0.0` preservation on in-ball inactive chunks for BOTH `M` and `G` (P2-1), and `max_frob_norm <= 0` ValueError.
3. **P0-2 (Gram support upper-bound derivative)**: Confirm `raw < 0`, `0 <= raw < norm_sq`, `raw == norm_sq` (50/50 split), and `raw > norm_sq` match PyTorch's `raw.clamp_min(0).minimum(norm_sq)`.
4. **P0-3 (Innovation clamp boundary)**: Confirm `(raw_inn >= 0.) & (raw_inn <= 1.)` matches `core.py:173`.
5. **P0-4, P0-5, P0-6, P1-3, P1-4**: Confirm shard count/outcome reconciliation, `load_prior` completeness + cross-length protocol/architecture/optimizer/dtype/torch_version checks, C1B `step0_transfer` independent arm check, checkpoint hardware/torch/triton/backend identity, and merge completeness gating.
6. **P1-5, P1-6, P1-7**: Confirm `SCHEDULEURM_PROGRESS` parses cleanly with `/home/erzhu419/.claude/skills/scheduler/eta_tracker.py`, `build_pilot_manifest.py` avoids `:g` collisions and excludes `.tmp`/`.lock`, and `cluster_env.sh` verifies `RMSNorm`, `triton`, `scipy`, `tqdm`.
7. **Frozen Guard**: Confirm `remapkv/phase2_benchmark.py` SHA-256 is unchanged (`c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`) and ZERO frozen MEIS v1 files or existing tests were edited.

Note: P1-1 (FP32 `decay=1e-6` cancellation matching PyTorch FP32) was explicitly deferred by Neon triage.
End strictly with `P0_COUNT: <N>`, `P1_COUNT: <M>`, and `VERDICT: PASS` (if `P0_COUNT == 0`) or `VERDICT: FAIL`.
