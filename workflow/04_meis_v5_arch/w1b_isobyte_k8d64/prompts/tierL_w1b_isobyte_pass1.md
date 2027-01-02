# Tier-L Pass 1 Read-Only Audit — MEIS v5 `W1B_ISOBYTE_K8D64`

You are performing an independent **`read-only` Tier-L Pass 1 forensic audit** of **`W1B_ISOBYTE_K8D64`** in `/home/erzhu419/mine_code/MEIS/.meis_v5_wt` (`meis-v5-hegel-attention`).
Respond in **English**.

## Audit Scope & Scientific P0 Threat-Model Boundary
ONLY bugs, crashes, silent NaNs/wrong denominators, cheating/spoilers, train/eval leakage, or inactive claimed mechanisms (`activation_count == 0`) reachable via **real production code paths / real benchmark generators** qualify as blocking **`P0`**.

Check strictly:
1. **Whitelist & Frozen Diff**: Verify `git status` and `git diff` touch ONLY the 6 whitelisted code/test files (`meis_v5/config.py`, `meis_v5/arms.py`, `meis_v5/train_w1b_isobyte_k8d64.py`, `tests/v5/test_week1b_v3.py`, `tests/v5/test_week1b_v4.py`, `tests/v5/test_w1b_isobyte_k8d64.py`), zero diff on `_binding_vectors`, `benchmarks/*`, `eval_regime_s.py`, prior trainers, and frozen v1–v4 archives.
2. **Directory Dim, Vectorized K=8 Math & FP32 Locks**:
   - `page_key` is `[64, 512]` and `q_bucket` is `[64, 128]` on full config; `_build_page_summaries` uses `self.page_key.out_features` (no hardcoded `address_dim`).
   - `_exhaustive_margins_and_scores` computes `P @ w` / `(1 - P) @ w` in FP32 with `shift = 0.5 * (x.max() + x.min())`, matching exact `logsumexp` margins and keeping `loss_sing` strictly inside `stages["bucket"]` with `scale=16.0, weight=sqrt(2)/15`.
   - `_BALANCED_BINARY_PARTITIONS` is NOT registered in `state_dict()`.
3. **Paired Seed-501 Initialization**:
   - `build_paired_isobyte_model` constructs `ref_model` (`d_dir=None`), retains first `d_dir` output rows of `page_key.weight` and `q_bucket.weight`, copies all other parameters bitwise, and restores exact post-init RNG state.
4. **Flat Top-8 Control & Leakage**:
   - `ablation="flat_top8"` selects global top-`t_limit` using public address scores only (`G0 == 0.0`), zero payload/label leak.
   - `page_directory_dim=None` omitted from `to_dict()`, preserving v1–v5 compatibility.

End with `VERDICT: PASS_P0_ZERO` or `VERDICT: P0_FOUND`.
