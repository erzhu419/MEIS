# Tier-L Pass 1 Read-Only Audit — MEIS v5 Week-1b-v5

You are performing an independent **`read-only` Tier-L Pass 1 forensic audit** of **Week-1b-v5** in `/home/erzhu419/mine_code/MEIS/.meis_v5_wt` (`meis-v5-hegel-attention`).
Respond in **English**.

## Audit Scope & Scientific P0 Threat-Model Boundary
ONLY bugs, crashes, silent NaNs/wrong denominators, cheating/spoilers, train/eval leakage, or inactive claimed mechanisms (`activation_count == 0`) reachable via **real production code paths / real benchmark generators** qualify as blocking **`P0`**.

Check strictly:
1. **Whitelist & Frozen Diff**: Verify `git status` and `git diff` touch ONLY the 6 whitelisted code/test files (`meis_v5/config.py`, `meis_v5/arms.py`, `meis_v5/train_week1b_v5.py`, `tests/v5/test_week1b_v3.py`, `tests/v5/test_week1b_v4.py`, `tests/v5/test_week1b_v5.py`), zero diff on `_binding_vectors`, `benchmarks/*`, `eval_regime_s.py`, prior trainers, and frozen v1–v4 archives. (Workflow files are tracked separately.)
2. **Exact Turn-6 Singleton CE Anchor Math & FP32 Locks**:
   - `_exhaustive_margins_and_scores` returns `(margins, z, t_canon)` in FP32 (`autocast(enabled=False)`), consistent for BOTH `K == 1` (`t_canon == t_pos`) and `K > 1` (remapped to canonical `_proto_sort_key` order!).
   - `loss_sing = F.cross_entropy((scale * z_gold.float()).unsqueeze(0), torch.tensor([t_canon], dtype=torch.long, device=z_gold.device))` uses `scale=16.0` (fixed) and `weight=sqrt(2)/15` (`0.09428090415820634`).
   - Added strictly inside `stages["bucket"]` (no extra stage key!).
   - Reuses gold-conditioned `address`; natural `conditional.detach()` diagnostics stay strictly separate; `eval_only=True` untouched.
3. **Backward Compatibility**: `v5_fields` omitted when default so v1/v2/v3/v4 checkpoints keep identical `to_dict()` and `state_dict()`.
4. **`train_week1b_v5.py` Integrity**: single arm `("c4_rtr",)`, `build_v5_cfg` sets `K=4, scale=16.0, weight=sqrt(2)/15`, `gpu_sec_cap=1800.0`, safe `step > 0` interrupted-eval guard, valid `SCHEDULEURM_PROGRESS:` logging.

End with `VERDICT: PASS_P0_ZERO` or `VERDICT: P0_FOUND`.
