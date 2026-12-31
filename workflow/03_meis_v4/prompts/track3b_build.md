# Neon Surgical Harness Prompt — MEIS v4 Track 3B (Smooth Mixed-Curvature Continuum `c -> 0+` + Fig. 3 Multi-Center MoE Meta + Learned Neural Bloom `M5`)

You are implementing **MEIS v4 Track 3B** on branch `v4/track3b-moe-curv` inside the isolated git worktree `/home/erzhu419/mine_code/MEIS/.meis_v4_wt_t3b`.
Respond strictly in **English**. Write clean, minimal, well-typed PyTorch code with concise English comments/docstrings.

## Hard File Whitelist & Frozen Boundaries
- **ONLY create/edit these 3 files**:
  1. `hegelkv/v4/track3b_moe_curvature.py`
  2. `hegelkv/v4/run_track3b.py`
  3. `hegelkv/tests/test_v4_track3b.py`
- **NEVER modify ANY other file** (especially `remapkv/`, `paper*/`, `phase*/`, `hegelkv/interface.py`, `hegelkv/__init__.py`, `hegelkv/modules/`, `hegelkv/quotient/`, `hegelkv/sota_bench/`, `hegelkv/executor.py`, `hegelkv/train_eval.py`, `hegelkv/r6_qwen_adapter.py`). Subclass or wrap frozen v3 classes cleanly inside `track3b_moe_curvature.py`.

## First: Inspect Existing Frozen Code (Read-Only)
Before coding, inspect:
- `hegelkv/modules/m4_vanilla.py` (`PoincareHierarchy`, `project_ball`, `expmap0`, `poincare_distance`)
- `hegelkv/quotient/m4_quotient.py` (`PoincareQuotientGeometry`, `QuotientDirectory`)
- `hegelkv/modules/m5_hegel.py` (`TypedViewContractRouter`) and `hegelkv/modules/m5_vanilla.py`
- `hegelkv/executor.py` (`_address_sketch`, `_address_bits`, `HegelKVExecutor`)
- `hegelkv/train_eval.py` (`_R5_EVAL_PREFERENCES`, `r5_goal_loss`, `_r5_metrics`, `build_arm`, `_evaluate`)
- `hegelkv/metrics.py` (`pareto_hypervolume_3d`, `worst_goal_floor`)

## What To Build

### 1. `hegelkv/v4/track3b_moe_curvature.py`

#### Part 3B-1: Smooth Mixed-Curvature Continuum (`MixedCurvaturePoincareGeometry`)
Goal: Unify hyperbolic `R3` (`m4_vanilla` `87.88%`) and Euclidean `R4` (`m4_hegel_eucl` `19.90%` vs `m4_vanilla` `15.18%`) inside one smooth, learnable multi-chart geometric module with zero singularity at `c -> 0+`!
1. **Exact $C^\infty$ Taylor-Safe Hyperbolic Primitives**:
   - `project_ball_smooth(x, c)`: for `c <= 0`, returns `x`; for `c > 0`, projects smoothly inside `(1 - 1e-4) / sqrt(c)` without dividing by zero (compute `sqrt(c.clamp_min(1e-12))` and blend via `torch.where(c > 0, ...)` safely so autograd never sees `0/0`!).
   - `expmap0_smooth(v, c)`: with `s = sqrt(c) * ||v|| / 2` (clamped safe for `c >= 0`), use `tanh(s) / s` for `s >= 1e-3` and exact Taylor `1 - s^2/3 + 2*s^4/15` for `s < 1e-3` (in `v` space: `0.5 * v * scale` matching `m4_vanilla.expmap0` convention; verify exact match at `c=1` and smooth limit `0.5 * v` at `c=0`!).
   - `poincare_distance_smooth(x, y, c)`: compute `dx = (1 - c*||x||^2).clamp_min(1e-7)`, `dy = (1 - c*||y||^2).clamp_min(1e-7)`, `chord = ||x - y||`, `denom = sqrt(dx * dy)`, `u = sqrt(c) * chord / denom`. For `u >= 1e-3`, `(2 / sqrt(c)) * asinh(u)`; for `u < 1e-3`, exact Taylor `(2 * chord / denom) * (1 - u^2/6 + 3*u^4/40)`! Check **both** forward value AND backward gradient w.r.t. `x`, `y`, and `c` are finite and smooth at `c = 0.0`, `1e-10`, `1e-6`, `1e-3`, `1.0`! (Be careful with `torch.where` NaN-gradient trap: clamp denominators inside the inactive branch!)
2. **`MixedCurvaturePoincareGeometry(nn.Module)`**:
   - `n_charts: int = 4` charts with individually learnable curvatures `c_h = F.softplus(raw_c_h).clamp(0.0, 10.0)` initialized spanning `[1e-4, 0.1, 1.0, 3.0]` (exact inverse softplus init, allowing charts to slide smoothly all the way to Euclidean `0` or steep hyperbolic `> 3`!).
   - Inherits `m4_vanilla`'s proven architecture: per-chart (or shared base + chart-projected) `query_radius`, `feature_radius`, 4-timescale radial `_mix`, `content_scale`, `temperature`, and radius anchor regularizer.
   - Query-conditioned chart mixing: `w_h(q) = softmax(W_chart(q))` over the `n_charts=4` charts combines chart scores `scores = sum_h w_h * score_h`! Keep `aux` logging clean and expose `curvatures_list()` and `last_chart_weights` for telemetry so we can inspect whether `R3` picks hyperbolic charts and `R4` picks near-Euclidean charts!
   - Optional pure quotient physical portals (`use_portal: bool = False`, reusing `QuotientDirectory(cfg, "portal", allow_stop=True)` with `quotient_peer_valid = False`, `ovr == 0.0`!).
   - Arms for 3B-1:
     - `t3b_mixed_curv`: `MixedCurvaturePoincareGeometry` + balanced `_Directory` (`V_AK` aligned init via `fork_rng`)
     - `t3b_mixed_curv_portal`: `MixedCurvaturePoincareGeometry` + `QuotientDirectory("portal")` pure physical portals (`V_AK`, `peer_score_off`, `ovr == 0.0`, optional `portal_warmup_steps`).

#### Part 3B-2: Fig. 3 Multi-Center MoE Meta + Learned Neural Bloom + Decoupled Budget (`MultiCenterMoEViewRouter` & `NeuralBloomSketch`)
Goal: Fix ALL 3 weaknesses discovered in `M5` (`m5_vanilla HV=0.0`, `m5_hegel HV=0.2565` but relies on handcrafted 256-bit Bloom, drops private acc to `57.1%`, and collapses to a binary 2-mode switch `dH = HV_7 - HV_2 = 0.0`!).
1. **`MultiCenterMoEViewRouter(nn.Module)`** (implements the `views` role cleanly matching `HegelKVExecutor`):
   - **Split-Center MoE (`n_centers: int = 4`)**:
     - Instead of a single shared FiLM center or hard 2-mode contract, maintain `K_c = 4` independent local meta-centers (`center_cond_U, center_cond_V` low-rank adapters + per-center depth/kind bias `[K_c, len(Kind)]` + per-center readout adapter + per-center `benefit_weight`).
     - Preference-and-query-conditioned MoE router: `pi = softmax(W_g([pref, goal_emb, q]) / tau_g)` over the `K_c` centers (with gentle load-balancing / orthogonal center-diversity regularizer `lambda_div * ||C_norm C_norm^T - I||_F^2` so centers specialize instead of collapsing to 1 mode!).
     - Log `center_utilization` (effective entropy / usage per center across preferences) and `pairwise_center_cos`!
   - **Decoupled Public/Private Budget Allocation (`decouple_budget: bool = True`)**:
     - Inside `allocate()`, follow the joint-plan resource-sharing contract from `m5_hegel.py` cleanly, AND when `decouple_budget=True` and `pref[..., 0] > 0` (the query group asks for `DETAIL`), reserve a guaranteed minimum feasibility slot for the top-scoring `DETAIL` candidate leaf so high-confidence public macro/sketch boosts can NEVER starve private leaf reads (directly addressing `m5_hegel`'s `57.1%` private drop!).
     - Keep `decouple_budget=False` available for exact paired ablation (`t3b_moe_learned_bloom` vs `t3b_moe_decoupled_full`).
   - Also keep `condition()`, `allocate()`, `adapt()`, and dependency-stamp hooks cleanly compatible with `HegelKVExecutor`!
2. **`NeuralBloomSketch(nn.Module)` (Learned Differentiable Public Summary — ZERO Private Leakage!)**:
   - Replaces `executor._address_sketch` (which used a hardcoded 256-bit hash in `m5_hegel`) with a **learned `B_bits: int = 128` differentiable soft-binary public summary**!
   - **STRICT ANTI-CHEATING**: Compute token bit probabilities `b_t = sigmoid(mlp(emb_public(redacted_tokens)))` where private tokens (`tokens >= syntax.NIBBLE`) are **hard-masked to zero BEFORE embedding/projection**! Pool bottom-up across physical pages via soft-OR (`1 - prod(1 - b_t)` computed stably as `1 - exp(sum(log(1 - b_t + eps)))`, or max/noisy-OR pooling with straight-through binarization option at eval!).
   - Integrate via a lightweight subclass `NeuralBloomExecutor(HegelKVExecutor)` that builds the learned public sketch cleanly from `batch.tokens` (redacting `>= syntax.NIBBLE` strictly!) and replaces `archive.address_sketch` inside `_prefill()` (without editing `executor.py`!).
   - Arms for 3B-2 (`R5 packed`):
     - `t3b_moe_only`: `MultiCenterMoEViewRouter` with NO Bloom sketch (`use_address_sketch=False`, `decouple_budget=False`)
     - `t3b_moe_learned_bloom`: `MultiCenterMoEViewRouter` + `NeuralBloomSketch` (`decouple_budget=False`)
     - `t3b_moe_decoupled_full`: `MultiCenterMoEViewRouter` + `NeuralBloomSketch` + `decouple_budget=True`

### 2. `hegelkv/v4/run_track3b.py`
Clean standalone CLI runner reusing frozen `hegelkv.train_eval` and `hegelkv.metrics`:
- `--regime {r3_compact, r4_native, r5_packed}`
- `--arm {t3b_mixed_curv, t3b_mixed_curv_portal, t3b_moe_only, t3b_moe_learned_bloom, t3b_moe_decoupled_full}`
- `--seed`, `--steps`, `--phases`, `--top-pages`, `--eval-lens`, `--eval-pairs`, `--eval-split`, `--batch-pairs`, `--lr`, `--grad-clip`, `--lambda-route`, `--lambda-event`, `--lambda-div`, `--portal-warmup-steps`, `--r5-goal-loss`, `--device`, `--amp`, `--output-json` (atomic JSON, `allow_nan=False`).
- For **`r3_compact` & `r4_native`**: log `accuracy`, `branch_B/E/D/F` (on R3), `j_rt`, `depth_std`, `hop_rate`, `ovr`, `learned_curvatures`, `chart_weights_mean`, `df_flips`, `q_drop`.
- For **`r5_packed`**: evaluate BOTH:
  - Standard **7-preference simplex grid** (`_R5_EVAL_PREFERENCES`), AND
  - Finer **15-preference continuous simplex sweep** (interior + edge points spanning $\Delta^2$)!
  - **Honest Two-Mode Falsifier (`HV_2`)**: Compute `HV_7`, `HV_15`, AND exact `HV_2` = maximum hypervolume achieved by ANY 2-point subset of the 7 evaluated preference points (matching Wave 4's `two_mode_result.json` falsifier!), reporting **`delta_H = HV_7 - HV_2`** (strictly proving whether the MoE walks a continuous Pareto front vs collapsing to 2 modes!), plus `private_acc` (`G0`), `macro_acc` (`G1`), `exception_acc` (`G2`), `worst_goal_floor`, `center_utilization`, `pairwise_center_cos`, `j_rt`, `effective_bits`.

### 3. `hegelkv/tests/test_v4_track3b.py`
Thorough pytest suite:
1. `test_taylor_smooth_curvature_continuity`: Verify `expmap0_smooth` and `poincare_distance_smooth` across `c in [0.0, 1e-10, 1e-8, 1e-5, 1e-3, 0.1, 1.0, 3.0]` have zero NaN/Inf in BOTH forward values AND backward grads (`x, y, c`), agree to `< 1e-5` across the `u=1e-3` switch threshold, and match `m4_vanilla` at `c=1.0` and exact Euclidean `2||x-y||` at `c=0.0`.
2. `test_mixed_curv_specialization_and_portal_zero_ovr`: Verify `MixedCurvaturePoincareGeometry` forward/backward with `R3` & `R4` tiny batches, gradients flow to `raw_c` and `W_chart`, and `t3b_mixed_curv_portal` enforces `ovr == 0.0`.
3. `test_neural_bloom_strict_redaction`: Mutate private payload bytes (`>= syntax.NIBBLE`) in `R5` tokens and assert `NeuralBloomSketch` outputs are **bitwise identical** (`torch.equal`).
4. `test_moe_diversity_and_budget_decoupling`: Verify orthogonal diversity loss shrinks pairwise center cosine, MoE utilizes `> 1` center across distinct preferences, and `decouple_budget=True` preserves `DETAIL` feasibility when `pref[0] > 0`.
5. `test_hv2_falsifier_exact`: Verify `compute_hv2_falsifier()` returns `delta_H == 0.0` on a synthetic 2-mode front and `delta_H > 0.0` on a genuine 3+-mode Pareto front.
6. `test_all_arms_micro_smoke`: Tiny CPU forward/backward/eval smoke for all 5 arms across `r3_compact`, `r4_native`, and `r5_packed` with zero NaN.

## Verification Before Finishing
1. Run `pytest -q hegelkv/tests/test_v4_track3b.py` and verify ALL pass.
2. Run tiny CLI smokes of `run_track3b.py` for `r3_compact`, `r4_native`, and `r5_packed` to `/tmp/t3b_smoke_*.json` (verify valid JSON, no NaN, clean up `/tmp`).
3. Confirm `git status --short` shows ONLY the 3 whitelisted files.
4. Commit cleanly on `v4/track3b-moe-curv` with message `v4(track3b): add smooth mixed-curvature continuum, multi-center MoE meta, and learned NeuralBloom`.
5. Print a concise summary of files created, test results, and commit SHA.
