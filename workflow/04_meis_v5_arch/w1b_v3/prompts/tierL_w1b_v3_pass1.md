# Tier-L Pass 1 Read-Only Audit — MEIS v5 Week-1b-v3 Two-Reader Micro-Repair

You are an independent **read-only** forensic auditor (`gpt-6.3-astra @ ultra`). Do NOT modify any files, do NOT run GPU jobs or pytest sweeps. Respond in **English** with a verdict (`VERDICT: PASS_P0_ZERO` or `VERDICT: P0_FOUND`) and a concise table of findings (`P0/P1/P2`, file:line, concrete trigger/impact, minimal fix).

## Scientific P0 Threat-Model Boundary
ONLY bugs, crashes, silent NaNs/wrong denominators, cheating/spoilers, train/eval leakage, or inactive claimed mechanisms reachable via **real production code paths / real datasets** qualify as blocking `P0`. Synthetic disk-tamper / private-key forgery probes and minor style preferences are max `P2`.

## Files to Audit (Diff vs `c1c4ec7`)
1. `meis_v5/config.py`
2. `meis_v5/arms.py`
3. `meis_v5/eval_regime_s.py`
4. `meis_v5/train_week1b_v3.py` (new)
5. `tests/v5/test_week1b_v3.py` (new)

Reference contract: `workflow/04_meis_v5_arch/w1b_v3/00_triage_decision.md`.

## Checklist
1. **Exhaustive `6,435`-partition directory supervision & random balanced training layout**: exact sign matrix `S` (`S[:,0]==+1`, row sums 0, no complementary duplicates, non-persistent), pure FP32 `z=E@u`, `delta=(tau/sqrt(B))*(S@z)`, `m=delta*S[:,t]`, `F.softplus(-m).mean()`, strictly target/payload-independent `torch.randperm` in training, matched `family_id`-seeded M7 twin partitions in eval (`random_balanced_pages`, `rank_stratified_pages`), 1-page inference unchanged (`O(Nd/B)`).
2. **Generic intra-header pairwise equality relation (`rel_attn`)**: public-only `_public_header_roles` (no hardcoded positions 7/10, no labels/case names, `R[1,2]==0` on duplicated `C`, works on 17-token 4-premise headers), FP32 attention softmax with masked pad rows (zero NaN), exact factored output `(attn @ v) + (attn * R).sum(-1, keepdim=True) * eq_val`, residual `R.amax(-1, keepdim=True) * eq_resid`, shared identically across `c4_rtr` and `direct_ptr`.
3. **Role-specific query/header matching**: strips `QUERY_SEP_ID` and optional `CONFIRM (15)` cleanly, applies `scope`+`entity` penalty in FP32 **before** `NULL` logit, exact `0.0` penalty on match, zero penalty on F1/F1-iso/capacity, NEVER reads `query_scope_id`, `query_entity_id`, `eligible_mask`, `meta`, or `is_valid_gt`.
4. **Frozen invariants & parity**: `_binding_vectors` verbatim untouched, legacy/v2 `to_dict()` compatibility, `benchmarks/*` & prior trainers untouched, zero diff on frozen paths, parity across `forward_sample`, `forward_train_batch`, `forward_eval_batch` (incl. `random_balanced_pages`, `rank_stratified_pages`, `force_gold_page_only_random`).
5. **`eval_regime_s.py` & `train_week1b_v3.py`**: `paired_conflicting_scopes_acc` and `other_17_events_errors` denominators, `s1_selected_null_count=None` when `no_reader`, `gates=dict(...)` copy hygiene, `dir_grad_norm`/`bucket_tau`/`lambda_scope`/`lambda_entity`/`eq_bias_abs_mean` telemetry, RNG preservation on resume, `arm_gpu_s_forecast` arithmetic.
