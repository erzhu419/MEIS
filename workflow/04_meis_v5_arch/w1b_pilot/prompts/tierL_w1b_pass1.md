# Tier-L Pass 1 — Independent Read-Only Audit of MEIS v5 Week-1b Three-Arm Repair Pilot

Please respond strictly in **English**.

You are performing **Tier-L Pass 1 (read-only)** on the Week-1b repair pilot implementation inside `/home/erzhu419/mine_code/MEIS/.meis_v5_wt` (branch `meis-v5-hegel-attention`, diff against `HEAD` `4533ae7`).

## Scope & Scientific P0 Threat-Model Boundary

**Files changed in this build** (verify zero drift outside whitelist):
1. `meis_v5/contracts.py`
2. `meis_v5/benchmarks/f3_atms_revision.py`
3. `meis_v5/arms.py`
4. `meis_v5/eval_regime_s.py`
5. `meis_v5/train_week1b.py`
6. `tests/v5/test_week1b_pilot.py`

**Strict Threat-Model Rule**:
- ONLY bugs, crashes, silent NaNs/wrong denominators, oracle/target/label leakage, cross-row leakage, cheating/spoilers, broken G0/G1/NULL/F3 invariants, or inactive claimed mechanisms reachable via **real production code paths / real benchmark generators** qualify as blocking **`P0`**.
- Synthetic adversarial tampering requiring manually forging on-disk JSON/checkpoint files or constructing impossible payloads never emitted by real code paths is **MAX `P2`** (log only; do NOT flag as `P0`).

## Audit Checklist (Verify Line-by-Line in Source)

1. **P0-1 — Stage-Wise Route Supervision (`meis_v5/arms.py`)**:
   - Are `bind`, `bucket`, and `terminal` stages normalized and averaged cleanly without NaN/Inf or silent zero-grad?
   - Does `F2` / `F3` suppress artificial binding CE (`has_binding_stage`)?
   - Does `c4_rtr` compute training-only gold-bucket auxiliary fine CE (`supervise_fine_on_gold_bucket=True`) without mutating natural inference (`selected_terminal_indices`, `selected_null`, `bucket_index`)?
   - Does `c2_fixed` preserve binding CE even when the target terminal is outside its 8-terminal shortlist?
2. **P0-2 — Decoupled `policy_eligible` vs `gt_valid` & Relational Header Encoder (`contracts.py`, `f3_atms_revision.py`, `arms.py`)**:
   - On `learned` F3, are `query_scope_id`, `query_entity_id`, and `memory.graph` strictly `None` and `eligible_mask` all-`True`, while `valid_targets` uses `r.is_valid_gt` strictly for BCE supervision and eval metrics?
   - Can `gt_valid` (`r.is_valid_gt`), `valid_binding_ids`, `valid_terminal_ids`, or `valid_paths` EVER leak into forward routing, eligibility, header encoding, or attention during natural inference?
   - Does the sequence-aware intra-header encoder + 2-round inter-header relational self-attention strictly read ONLY `header_token_ids` of actually inspected headers (zero `payload_token_ids` leakage, zero uninspected-header leakage, preserving `direct_ptr` `12.11%` ceiling on `F1 isolated_access`)?
3. **P0-3 — Explicit `NULL` Action & `NO_SUPPORT` Value (`arms.py`)**:
   - Does `NULL` participate in terminal softmax/argmax cleanly (and stay disabled for `c1_sparse`/`c1_diff` `k=16` competing F2)?
   - When `NULL` wins or zero eligible terminals exist, does `cross_attention` consume `self.null_value` (zero payload read from any unrelated record like `B` in `C=A&B`)?
   - Are unsupported F3 worlds supervised with `NULL` in `route_loss` and `null_value` in `teacher_route=True` `answer_loss`?
4. **Differentiable `forward_train_batch` & `train_week1b.py`**:
   - Are `answer_logits`, `route_loss`, `valid_logits`, `values`, `null_value`, and relational header encoder all 100% differentiable in `forward_train_batch`?
   - Is cross-row isolation exact (`PAD_ID` right-padding + unique row segments; zero leakage between packed short worlds)?
   - Does `train_week1b.py` produce exact `73` worlds and exact `216` answer labels/update (`1` FineWeb `4096`, `16` F1 std, `8` F1 iso, `32` F2 `M1:12/M2:8/M3:4/M4:4/M5:4`, `16` F3 `8 typed/8 learned`), exact loss weights `0.25/0.0/0.45/0.20/0.10/0.0`, exact independent denominators, and exact `.opt.pt` save/resume determinism?
   - Check `eval_regime_s.py` `typed_events` & `learned_events` formulas (especially `balanced_acc`, `supported_acc`, `unsupported_acc`, `survival_acc`, `revocation_acc`, `restoration_acc`, `aliasing_acc`) and `dev_seed=202702` / `split="dev"` consistency (`n_families=128`).
   - Check **budget & throughput risks** in `train_week1b.py`: does anything in `train_week1b.py` silently explode GPU memory or step time (`> 5.273 s/update` target)? Check `eval_every=[64,128,256,512]` and `H_forecast` math!
5. **Consistency Check (`forward_sample` vs `forward_eval_batch` vs `forward_train_batch`)**:
   - Are there any subtle discrepancies between single-sample, batched eval, and batched train paths (e.g., `null_key` bias, `relational` encoder header ordering/masking, `doc_ids` masking on `delta`, `BF16` autocast dtypes, `eval_only` skipping loss tensors)?
   - Verify `git diff --stat 4533ae7` shows zero modifications outside the 6 whitelisted files.

## Required Output Format

1. **`VERDICT`**: `PASS_P0_ZERO` or `FAIL_P0_FOUND`
2. **Findings Table**: ID (`L1-01`, ...), Severity (`P0`/`P1`/`P2`), File:Line, Concrete real-runtime trigger & failure impact, Minimal surgical fix.
3. **Checklist Summary**: One-line `PASS`/`FAIL`/`NOTE` for each of items 1–5 above.
4. Keep concise, factual, and strictly grounded in actual line numbers read from disk. Do NOT modify any files.
