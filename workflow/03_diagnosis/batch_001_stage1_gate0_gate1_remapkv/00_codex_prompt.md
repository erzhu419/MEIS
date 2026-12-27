# Neon Surgical Harness Prompt — Batch 001: Stage-1 `ReMapKV` Gate 0 Math Reference & Phase I Address-Isolation Benchmark

Please respond entirely in **English**.

## 1. Mission & Strict Scope
You are implementing **Stage 1 (Gate 0 + Phase I / Gate 1)** of **ReMapKV** (`md/MEIS_v2_1_remapkv_plan.md`, locked v2.1.1 spec after GPT-6.3 Astra Pro Turn-2 `CONDITIONAL GO`). Read `md/MEIS_v2_1_remapkv_plan.md` and `workflow/ROADMAP.md` first for full exact equations and gate criteria.

### Strict File Whitelist (DO NOT TOUCH FROZEN MEIS v1 FILES)
- **Allowed to create/edit**: ONLY files inside `/home/erzhu419/mine_code/MEIS/remapkv/`:
  - `remapkv/__init__.py`
  - `remapkv/core.py`
  - `remapkv/benchmark.py`
  - `remapkv/phase1_experiment.py`
  - `remapkv/tests/__init__.py`
  - `remapkv/tests/test_gate0_math.py`
  - `remapkv/tests/test_benchmark_phase1.py`
- **STRICTLY FORBIDDEN**: Do NOT modify ANY file in `phase1_mvp/`, `phase2_prior_library/`, `phase3_embedding/`, `phase4_structure/`, `phase5_evaluation/`, `paper/`, `paper1/`, `paper3/`, `paper_unified/`, `boxing-gym/`, `md/`, `reviews/`, or `workflow/`.
- **Anti-Drift / Scope Guard (HOLD items — DO NOT build in Batch 001)**:
  - Do NOT build the 2nd concentric shell (`A5/A6`), Quest min/max envelope, 4-branch sufficiency fusion, fetch-skipping gate, Option B Frobenius coherence score, or Regime 2 pretrained adapter.
  - Build ONLY **Stage-1 Single-State `ReMapKV`** (Gate 0 math reference + Phase I address-isolation benchmark & Gate 1 trainer/evaluator).

### Python / CUDA Environment
- Use `/usr/bin/python3` (PyTorch `2.8.0+cu128`, CUDA available on NVIDIA RTX 4060 Laptop GPU 8 GiB VRAM).

---

## 2. Exact Mathematical & Implementation Specification

### 2.1 `remapkv/core.py` — Stage-1 Single-State `ReMapKV` Core Math Primitives
Implement cleanly typed, batched, GPU-compatible PyTorch modules/functions with zero hand-waving:

1. **Exact Signed Normalization (`signed_norm`)**:
   - `signed_norm(z, eps=1e-6) -> (z_norm, valid_mask)`:
     - `norm = z.norm(dim=-1, keepdim=True)`
     - `z_norm = z / norm.clamp(min=eps)` (strictly `||z_norm||_2 <= 1`, exact signed directions, NO SiLU before L2 norm!)
     - `valid_mask = (norm.squeeze(-1) >= eps)` (boolean mask; invalid keys/values must be masked from write admission!)

2. **Full Gram Support Estimator via Cholesky (`gram_support_cholesky`) + Diagonal Ablation (`diagonal_support`)**:
   - Given PSD Gram matrix `G: (..., d_k, d_k)`, query keys `K: (..., d_k, T)` (or `(..., T, d_k)` — document exact shape convention clearly and keep consistent!), and `lambda_g > 0`:
     - Solve `(G + lambda_g * I) Y = K` via `torch.linalg.cholesky` + `torch.cholesky_solve` (**NO explicit `torch.linalg.inv`**; run Cholesky in FP64 if input is FP64, else FP32!).
     - Compute `f_sup = ||k||^2 - lambda_g * sum(k * Y)` = `k^T G (G + lambda_g I)^{-1} k`.
     - Clamp tiny floating-point excursions to `[0.0, ||k||^2]` — **MUST return exact `0.0` at `k == 0`** (closing Amendment `R2-01`!).
   - Also provide `diagonal_support(G_diag, K, lambda_g)` (`sum(k_j^2 * g_j / (g_j + lambda_g))`) as an explicit ablation helper (never silently replacing full Gram).

3. **Guarded Directional Innovation (`guarded_directional_innovation`)**:
   - Given `v_hat = M_prev @ k` and target `v`:
     - If `min(||v_hat||_2, ||v||_2) < eps`: return `0.0` (NOT `0.5`!).
     - Otherwise: `0.5 * (1.0 - (v_hat * v).sum(-1) / (||v_hat||_2 * ||v||_2))`, clamped to `[0.0, 1.0]`.

4. **Hard-Zero Deadzone Write Gate (`deadzone_gate`)**:
   - Enforces `0 <= tau < 1`, `0 <= eta <= 1`.
   - `p = torch.sigmoid(admission_logits)`
   - `g = ((p - tau) / (1.0 - tau)).clamp(0.0, 1.0)`
   - `alpha = eta * g` (masked to exact `0.0` where `~valid_k | ~valid_v`).
   - **NO positive minimum activity budget**!

5. **Mode S — Exact Sequential Semantic Reference (`C = 1`, `mode_s_step` & `mode_s_forward`)**:
   - Default `lambda_decay = 0.0`, `rho = 1.0`, optional Frobenius ball projection `max_frob_norm: float | None = None`.
   - At each step $t$:
     1. **Read-before-write** from preceding `(M, G)`: `r_t = M @ q_hat_t`, `delta_q_t = gamma_t * (P_Q @ r_t)`, `q_tilde_t = q_t + delta_q_t`.
     2. Compute `s_resp = ||M @ k_t||_2`, `f_sup` via `gram_support_cholesky`, `delta_t` via `guarded_directional_innovation`.
     3. Compute admission logits `h_phi(x_t, f_sup, s_resp, delta_t)` and `alpha_t = deadzone_gate(...)`.
     4. **Bitwise no-op guarantee**: If `torch.all(alpha_t == 0)` and `rho == 1.0` and `max_frob_norm is None`, keep `(M, G)` **bitwise identical** (no floating-point arithmetic touching `M` or `G`!).
     5. Otherwise apply pre-step damping `D_t = 1.0 - lambda_decay * alpha_t`, `M_damped = D_t * M`, `M_next = M_damped + alpha_t * (v_t - M_damped @ k_t) @ k_t^T`, `G_next = rho * G + alpha_t * (k_t @ k_t^T)`, and optional Frobenius ball projection `M_next = frobenius_project(M_next, max_frob_norm)`.

6. **Mode W — Fixed-Gate Chunk Upper-Triangular WY Recurrence (`mode_w_chunk_wy` & `mode_w_chunk_sequential_ref`)**:
   - Explicit recurrence definition for chunk $c$ of length $C \in \{1, 4, 16, 32\}$ with **predetermined chronological gates** `alpha_c: (..., C)` in `[0, 1]`, keys `K_c: (..., d_k, C)`, values `V_c: (..., d_v, C)`:
     - Pre-chunk scalar damping: `alpha_bar = alpha_c.mean(dim=-1)`, `D_c = 1.0 - lambda_decay * alpha_bar`, `M0 = D_c * M_prev`.
     - If `torch.all(alpha_c == 0)` and `rho == 1.0`: return `(M_prev.clone(), G_prev.clone())` (**bitwise identical**!).
     - Strictly upper-triangular inner product: `U_c = torch.triu(K_c.transpose(-1, -2) @ K_c, diagonal=1)` (shape `(..., C, C)`).
     - `rhs = (V_c - M0 @ K_c) * alpha_c.unsqueeze(-2)` (shape `(..., d_v, C)`).
     - Solve `E_c @ (I + U_c @ diag(alpha_c)) = rhs` cleanly without inverting `A`:
       - Let `L_T = I + alpha_c.unsqueeze(-1) * U_c.transpose(-1, -2)` (unit **lower** triangular!).
       - Solve `L_T @ E_c^T = rhs^T` via `torch.linalg.solve_triangular(L_T, rhs.transpose(-1, -2), upper=False, unitriangular=True)` -> `E_c = sol.transpose(-1, -2)`.
       - `M_c = M0 + E_c @ K_c.transpose(-1, -2)`.
     - Update support Gram matrix: `G_c = rho * G_prev + (K_c * alpha_c.unsqueeze(-2)) @ K_c.transpose(-1, -2)`.
   - Also implement `mode_w_chunk_sequential_ref` executing the exact same pre-chunk damping `D_c` followed by the chronological Python loop `for i in range(C): M = M + alpha_i * (v_i - M @ k_i) @ k_i^T` for Gate 0 equivalence verification!

7. **Exact Linear Residual Simulator (`ExactResidualSimulator`)**:
   - Given `W_Q: (d_q, d_model)` (full row rank) and `P_Q: (d_q, d_v)`, constructs `B = torch.linalg.pinv(W_Q) @ P_Q` and computes `q_res = W_Q @ (x + B @ (gamma * r))`, proving exact numerical identity with `W_Q @ x + gamma * (P_Q @ r)`.

8. **Unified NoPE Semantic Archive Router (`NoPESparseArchiveRouter`)**:
   - Scores immutable unrotated archive page addresses `a_b: (B_batch, num_pages, d_q)` against transported query `q_tilde: (B_batch, T_q, d_q)` via `s_{t,b} = (q_tilde @ a_b^T) / sqrt(d_q)`.
   - Supports Top-$K$ (`K=1` primary, `K=2` secondary) selection shared across heads, exact NoPE fine attention over selected page's unrotated keys `K_sem` and values `V`, and returns soft page distribution `softmax(s / temp)` for functional KL $D_{\text{target}} / D_{\text{collateral}}$!

9. **Contrastive Address InfoNCE Loss (`contrastive_address_loss`)**:
   - Computes InfoNCE on `(M @ k_a, v_a)` against candidate value bank, **explicitly accepting a `same_value_mask` or value-similarity mask that excludes ANY negative semantically identical to the current target** (including restored historical values after `A -> B -> A`!).

10. **Single-Write Routing-Margin Leverage Helper (`compute_single_write_margin_delta`)**:
    - Computes exact theoretical `Delta_m(q) = (gamma * alpha / sqrt(d_h)) * (k^T q_hat) * (a_+ - a_-)^T P_Q (v - M k)` and verifies rank-1 property `rank(Delta_S) <= 1` and collateral upper bound.

---

### 2.2 `remapkv/tests/test_gate0_math.py` — Complete Gate 0 Verification Suite
Write comprehensive `pytest` tests covering **every** Gate 0 requirement (fast, deterministic seeds, zero flaky checks):
1. `test_mode_w_fp64_equivalence`: 200+ randomized trials across `C in {1, 4, 16, 32}`, `d_k=32, d_v=24`, partial zero gates, all-zero gates, repeated keys, nonzero damping -> max abs error `< 1e-10`.
2. `test_mode_w_fp32_equivalence`: bounded trials -> max abs error `< 1e-5` (and log long-sequence drift separately).
3. `test_wy_chronological_overwrite_sign`: explicit `k1=k2=e1, v1=+1, v2=-1, alpha1=alpha2=1` -> proves `M_2 == -1` (NOT `+1`!).
4. `test_analytical_backward_finite_diff`: `torch.autograd.gradcheck` / finite-diff relative error `< 1e-4` on smooth Mode W & Mode S cases (including `gram_support_cholesky`!).
5. `test_zero_write_bitwise_noop`: true zero-write chunk leaves both `M` and `G` **bitwise identical** (`torch.equal`) in both Mode S and Mode W.
6. `test_causal_future_token_invariance`: perturbing future tokens `t > t0` produces **exact zero change** to outputs at `t <= t0`.
7. `test_frobenius_stability_bound`: 500+ randomized chunk trials verify `||M_c||_F^2 <= (1 - lambda*alpha_bar)^2 ||M_{c-1}||_F^2 + C * alpha_bar + 1e-12` and multi-chunk cap `max(||M_0||_F^2, C/lambda)`.
8. `test_gram_support_zero_and_orthogonality`:
   - `f_sup(0) == 0.0` at `G == 0` AND `G != 0`;
   - subunit key `0 <= f_sup(k) <= ||k||^2`;
   - verifies GPT's exact non-axis-aligned orthogonal check (`k_+ = (1,1)/sqrt(2), k_- = (1,-1)/sqrt(2), G = k_+ k_+^T, lambda_g=1`: Full Gram gives `0.5` vs `0.0`, while Diagonal gives `1/3` vs `1/3`!).
   - guarded empty-prediction `delta_t == 0.0`.
9. `test_mode_s_double_flip_restoration_and_margin`: `A -> B -> A` under Mode S restores `A` when `alpha > 0.5`; verifies exact `alpha > 0.5` overwrite margin threshold!
10. `test_exact_linear_residual_simulator`: `ExactResidualSimulator` matches explicit `W_Q @ x + gamma * P_Q @ r` to `< 1e-12` (FP64).
11. `test_nope_router_score_consistency_and_leverage_identity`: verifies NoPE routing score matches exact unrotated fine-attention score space, verifies single-write `Delta_m(q)` identity to `< 1e-12`, and verifies `rank(Delta_S) <= 1`!
12. `test_infonce_excludes_restored_target`: verifies restored target in `A -> B -> A` is masked out of negatives!

---

### 2.3 `remapkv/benchmark.py` — Phase I Counterfactual Alias & Global-Rule Revision Benchmark
Design a fast, clean, GPU-friendly, fully randomized benchmark generator supporting **both** fast smoke configs and the exact v2.1.1 primary configuration:
- **Primary Config**: `seq_len = 4096` (and scalable to `16384` with proportionally scaled `num_pages`!), `num_pages = 128` (`page_size = 16` tokens/page, archive = 2048 tokens; event/distractor stream = 2048 tokens), `num_aliases = 8`, `chunk_size = 16`, `local_window = 128`, random 32-bit payloads (`uint32` stored exclusively in archive payload table — NEVER exposed to Phase I recurrent module or address summaries `a_b`!).
- **Clean Factorized Phase-I Representation**:
  - Each episode generates randomized orthonormal/Gaussian entity, relation, record-address, and rule-token embeddings (or discrete token IDs mapped via shared embedding table, randomized per episode so NO episode-memorization shortcut is possible!).
  - **Paired Counterfactual Episodes (`Control` vs. `Revision`)**:
    - Identical 128-page immutable archive (shuffled record IDs `K_0 .. K_127` with independent random 32-bit payloads);
    - Identical initial binding stream (`Alias_a -> K_{init(a)}` for 8 aliases) and identical distractor stream;
    - Forked ONLY at the revision event: `Control` revises an *unrelated* alias (`NOVA -> K_new`) while `Revision` revises the *queried* alias (`MIRA -> K_new`, where `K_new` is uniformly sampled from the other 127 records!).
    - Query asks for `MIRA`'s payload (plus an **unrelated probe query** for a non-flipped alias to measure collateral damage!).
- **All 12 Stress Conditions** (callable by condition name for targeted Gate 1 evaluation):
  1. `no_revision`
  2. `single_alias_flip` (primary counterfactual paired suite)
  3. `two_hop_chain` (`Alias_2 -> Alias_1 -> K_target`, flipping `Alias_1`)
  4. `intra_chunk_double_flip` (`A -> B -> A` and `A -> B -> C` within one chunk `C`)
  5. `offset_and_lag_sweep` (parametrized update offset `mod C` and query lag `1, 2, 4, 8, 16, 32, 128, 512`)
  6. `correlated_keys` (binding keys constructed with controlled cosine correlation `rho_key = 0.5`)
  7. `quoted_hypothetical_rejected` (non-binding statements like `hypothetical: MIRA -> K_fake` marked by context flag — tests whether admission gate rejects non-binding updates!)
  8. `lexical_distractor` (distractor token mentioning `K_new` without binding it to `MIRA`)
  9. `unrelated_bindings` (measures collateral preservation across all unflipped aliases)
  10. `global_rule_compatible` (**One-to-Many Compatible Global Rule Revision**: 1 shared rule key redirects 8+ dependent entity queries to compatible new pages without rewriting individual records) AND `global_rule_incompatible_perm` (**Rank-1 Negative Control**: 2 positively aligned queries requiring opposite swaps `A->B` and `B->A` under a single shared rule key!)
  11. `global_rule_plus_local_churn` (1 slow global rule + high-frequency local entity churn — sets up Gate 3 proving ground)
  12. `ood_aliases_templates` (held-out unseen alias/relation directions & unseen update templates)

---

### 2.4 `remapkv/phase1_experiment.py` — Phase I Address-Isolation Trainer & Gate 1 Evaluator
Implement a clean CLI script (`/usr/bin/python3 -m remapkv.phase1_experiment ...`) supporting `--smoke` (fast <30s verification on RTX 4060) and full `--gate1` evaluation (`--seeds 0,1,2`, `--eval-pairs 2048`, `--seq-len 4096`, `--num-pages 128`):
- **Phase I Architecture**:
  - Uses explicit binding factorization (`k_addr(entity, relation)`, `v_bind(object)`), `ReMapKV` single-state `(M, G)` (configurable Mode S vs Mode W, Full Gram vs Diagonal support ablation), dedicated query transport `q_tilde = q + gamma * P_Q @ r`, and `NoPESparseArchiveRouter` (`K=1` page fetch!).
  - Archive payloads are strictly isolated from `(M, G)` and page summaries `a_b`; deterministic 32-bit payload copy from the selected page evaluates exact answer accuracy while training uses differentiable `L_route + lambda_a * L_addr + lambda_e * L_event`.
- **Mandatory Baselines Evaluated Alongside `ReMapKV`**:
  - `OracleAddressSelector` (uses true current binding address -> must verify `>= 99%`);
  - `BlindOnePageSelector` (uses raw unmodulated `q` over static initial archive -> must verify `<= 2%` on randomized flipped trials!).
- **Mandatory Diagnostics & Gate 1 Report (JSON saved to `remapkv/runs/phase1_gate1/`)**:
  - Post-revision target-page selection accuracy, stale-page selection rate, paired both-correct rate (`Control` AND `Revision` both exact 32-bit payload match!), unrelated-query accuracy degradation;
  - **Counterfactual Interchange Intervention**: fix immutable archive, swap ONLY `Delta_q_host <- Delta_q_donor` between paired Control & Revision worlds, and report target-page flip rate, stale-page suppression, answer flip rate, and unrelated-query invariance;
  - **Soft-page Functional KL** $D_{\text{target}}$ vs. $D_{\text{collateral}}$ (finite, using softmax page distributions);
  - **Chunk-offset sweep variance** across offsets `0..C-1` and **Mode S vs. Mode W** comparison on `intra_chunk_double_flip` (`A -> B -> A`);
  - **Rank-1 Leverage Verification**: report accuracy on `global_rule_compatible` vs. `global_rule_incompatible_perm` (negative control!);
  - **Telemetry**: pairwise gradient cosine alignment $C_{ij}$ between `L_route`, `L_addr`, `L_event`, key Gram effective rank, mean pairwise key cosine, distractor write rate (`mean(g_t)` and `frac(g_t == 0)` on distractors!), and post-update overwrite margin `sim(M k, v_new) - sim(M k, v_old)`.
  - Explicit `gate1_pass` summary dictionary checking every Gate 1 criterion.

---

## 3. Verification Commands You MUST Run Before Finishing
1. Run full Gate 0 + benchmark unit tests:
   `/usr/bin/python3 -m pytest remapkv/tests/ -v`
2. Run a fast CUDA smoke test of Phase I (`--smoke`, e.g., quick training + eval + counterfactual interchange + stress checks):
   `/usr/bin/python3 -m remapkv.phase1_experiment --smoke --device cuda`
3. Verify `git status -s` shows ONLY files under `remapkv/` (zero edits to any frozen MEIS v1 directory!).
4. Report exact test pass counts, Gate 0 numerical tolerances achieved, and Phase I smoke metrics in your final reply.
