# Tier-L Pass 1 Read-Only Audit — MEIS v5 Week-1b-v4

You are performing an independent **`read-only` Tier-L Pass 1 forensic audit** of the **Week-1b-v4** build in `/home/erzhu419/mine_code/MEIS/.meis_v5_wt` (`meis-v5-hegel-attention`).
Respond in **English**.

## Audit Scope & Scientific P0 Threat-Model Boundary
ONLY bugs, crashes, silent NaNs/wrong denominators, cheating/spoilers, train/eval leakage, or inactive claimed mechanisms (`activation_count == 0`) reachable via **real production code paths / real benchmark generators** qualify as blocking **`P0`**. Do NOT raise synthetic disk-tamper / private-key forgery / off-roadmap pedantry as `P0`.

Check strictly:
1. **Whitelist & Frozen Diff**: Verify `git status` and `git diff` touch ONLY the 6 whitelisted files (`meis_v5/config.py`, `meis_v5/arms.py`, `meis_v5/eval_regime_s.py`, `meis_v5/train_week1b_v4.py`, `tests/v5/test_week1b_v3.py` [legacy omission only], `tests/v5/test_week1b_v4.py`), with ZERO diff on `_binding_vectors`, `meis_v5/benchmarks/*`, prior trainers, and frozen v1–v4 archives.
2. **Exact K=4 Balanced Sub-Page Prototype Math & FP32 Locks**:
   - `_build_page_summaries` sorts each page by stable `record_id`-hashed `_proto_sort_key` (independent of payload, header tokens, key, query, label, and `physical_pos`), splits into `K` balanced groups via `divmod(m, K)`, normalizes each non-empty group by `sqrt(|P_{pk}|)`, masks empty prototypes `-inf`, and runs strictly in FP32.
   - `_score_pages` computes `logsumexp(tau * u^T s_{pk}) - log(num_valid_protos)` in FP32 (NOT ordinary averaging!).
   - `_exhaustive_margins` canonicalizes `live_phys` by `_proto_sort_key`, builds non-persistent `I` in exact row-for-row alignment with `_balanced_sign_matrix`, gathers SCALAR `z[I]` (never materializing `[P, 2*B, d]`), computes `pair_scores = (tau / sqrt(G)) * z[I].sum(-1)`, `page_logits = logsumexp(pair_scores, -1) - log(K)`, `margins = S[:, t_canon] * (page_logits[:, 0] - page_logits[:, 1])`, strictly in FP32.
   - Natural `conditional.detach()` diagnostics (`exhaustive_dir_acc`, `exhaustive_dir_mean_margin`) are kept separate from gold-binding `address` loss.
3. **Turn-5 Dossier Corrections**:
   - `page_layout` is cleanly separated from `ablation` across `forward_sample`, `forward_eval_batch`, `_resolve`, `_partition_live_terminals`, and `_eval_variants_batch`, ensuring `page_layout="random_balanced"` + `ablation="no_binding"` runs on identical pages to natural `random_balanced`.
   - `random_balanced` uses `record_id`-hashed `_page_sort_key` so F1 `std`/`reord` pairs AND M7 twins share exact record-to-page and record-to-prototype memberships.
   - `rank_stratified` sorts by `(header_token_ids[-1], record_id)` before splitting.
4. **Backward Compatibility & Leakage**:
   - Default `page_directory_num_prototypes=1` is omitted from `to_dict()`, preserving v1/v2/v3 checkpoint configs and `state_dict`s.
   - Zero payload/label leakage into page assignments, prototype groupings, or `bucket_logits`.
   - `_BALANCED_PROTO_INDEX` is NOT registered in `state_dict()`.
5. **`train_week1b_v4.py` Integrity**:
   - Single arm `("c4_rtr",)`, `build_v4_cfg` sets `K=4`, `gpu_sec_cap=1800.0`, atomic/interrupted-eval safe checkpointing, valid `SCHEDULEURM_PROGRESS:` logging.

## Output Format
End with a clear verdict line:
- `VERDICT: PASS_P0_ZERO` (if 0 real-runtime P0s), OR
- `VERDICT: P0_FOUND` (listing exact file:line, reproduction, severity P0/P1/P2, and minimal fix).
