# Neon Surgical Harness Contract — Regime 2 Dedicated `NoPEPageRouter` Stage A (Correctness & Experimental Isolation)

Please respond strictly in **English**.

## Objective
Implement Turn-11 Stage A (Correctness Lock) for the dedicated layer-12 shared-subspace `NoPEPageRouter` in three NEW isolated files under `remapkv/`, without touching ANY frozen or existing production file.

## Strict File Whitelist (DO NOT TOUCH ANYTHING OUTSIDE THIS LIST)
You may ONLY create/edit:
1. `remapkv/regime2/nope_router.py`
2. `remapkv/regime2/nope_router_runner.py`
3. `remapkv/tests/test_nope_router.py`

**HARD ANTI-DRIFT BAN — NEVER MODIFY**:
- `remapkv/core.py` (frozen SHA-256 `11373479b67647baf5dd66e9df61fb89da8685125703c4def9e31afe3605ae76`)
- `remapkv/phase2_benchmark.py` (frozen SHA-256 `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`)
- `remapkv/regime2/rope_adapter.py`, `remapkv/regime2/stage0a_benchmark.py`, `remapkv/regime2/stage0a_runner.py` (frozen v5.2.2 production path)
- Any MEIS v1 directory (`phase1_mvp/`..`phase5_evaluation/`, `paper*/`, `boxing-gym/`, `reference/`).

Read existing references first so you reuse exact interfaces cleanly:
- `remapkv/core.py` (`signed_norm`, `mode_w_chunk_wy`, `guarded_directional_innovation`, `diagonal_support`, `frobenius_project`)
- `remapkv/regime2/rope_adapter.py` (`RopeAdapter`, `hash_prefix_kv`, `Prefix`)
- `remapkv/regime2/stage0a_benchmark.py` (`Pair`, `World`, `make_pair`, `make_neutral_directive_pair`, `redact_archive_payloads_for_writer`, `rebind_archive_payloads`, `_SPLITS`, `_VAULTS`, `_VERBS`, `_NOTICES`, `_fill`, `_PAGE_INSET`, `_MASK`, `_HEADER`, `_QUESTION`)
- `remapkv/regime2/stage0a_runner.py` (`_load`, `_ids`, `_worlds`)
- Archived reference probes: `remapkv/runs/regime2_stage0a/option2a_probes_s79/scripts/probe4_nope_router_qwen.py`, `probe4b_nope_router_fair.py`, `probe4c_converged_nope.py`.

---

## Detailed Engineering Specification

### 1. `remapkv/regime2/nope_router.py`

#### 1.1 Exact Token-Decay GDN (`exact_gdn_chunk_wy` & `exact_gdn_sequential_ref`)
Fix Turn-11 `P0-01` completely!
- Published Gated DeltaNet recurrence for token $t = 1, \dots, C$:
  $$M_t = d_t M_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$$
  with $d_t \in (0, 1]$, $\beta_t \in [0, 1]$, unit-norm $k_t, v_t \in \mathbb{R}^D$.
- Implement **`exact_gdn_sequential_ref(M_prev, G_prev, K_c, V_c, alpha_c, decay_c, max_frob_norm=None)`**: exact chronological loop applying $M_t = d_t M_{t-1} + \alpha_t (v_t - d_t M_{t-1} k_t) k_t^\top$ (equivalently $M_{\text{dec}} = d_t M_{t-1}$, $M_t = M_{\text{dec}} + \alpha_t(v_t - M_{\text{dec}} k_t) k_t^\top$) and updating $G_t = d_t G_{t-1} + \alpha_t k_t k_t^\top$ (or matching Gram), with optional `core.frobenius_project(M, max_frob_norm)` at chunk end.
- Implement **`exact_gdn_chunk_wy(M_prev, G_prev, K_c, V_c, alpha_c, decay_c, max_frob_norm=None)`** using the exact algebraic identity:
  - Let `K_c, V_c` have shape `(..., D, C)`, `alpha_c, decay_c` have shape `(..., C)` with `decay_c = decay_c.clamp_min(1e-6)`.
  - Compute exact suffix products in log-space (FP64-safe, preserving autograd!):
    - `log_d = decay_c.log()`
    - `D_tot = log_d.sum(dim=-1).exp()` (product of all $d_1 \cdots d_C$)
    - `s_i = \prod_{j=i+1}^{C} d_j`: reverse exclusive cumsum of `log_d` -> `.exp()` (so $s_C = 1.0$, $s_{C-1} = d_C$, ..., $s_1 = d_2 \cdots d_C$).
    - Call `M_out, _ = core.mode_w_chunk_wy(M_prev * D_tot[..., None, None], G_prev, K_c, V_c * s_i.unsqueeze(-2), alpha_c, max_frob_norm=max_frob_norm)`.
    - For $G$: `G_out = G_prev * D_tot[..., None, None] + (K_c * (alpha_c * s_i).unsqueeze(-2)) @ K_c.mT` (matches `G_t = d_t G_{t-1} + \alpha_t k_t k_t^\top` identically!).
  - Must match `exact_gdn_sequential_ref` to `< 1e-12` (FP64) / `< 1e-5` (FP32) on forward AND `< 1e-10` (FP64) / `< 1e-4` (FP32) on gradients wrt `(M_prev, K_c, V_c, alpha_c, decay_c)`.

#### 1.2 Unified `NoPEPageRouter` Supporting All 7 Arms + Controlled Ablations
Define `ROUTER_ARMS = ("c0_static", "query_blind", "slot_memory", "a2_gdn", "a4_wy", "a4_innov", "a3_residual")`.
- Common hyperparameters: `hidden: int`, `d_state: int = 64`, `chunk_size: int = 64`, `init_bias: float = -4.5`, `gdn_decay_bias: float = 9.5`, `score_mode: str = "lse"` (`"lse"` with `tau=0.08` or `"amax"`), `tie_addr: bool = True`, `normalize_read: bool = False`, `n_slots: int = 8`.
- **Shared Core Submodules** (constructed FIRST in identical order across all arms so master-init copying is clean and exact):
  - `W_ent`: `nn.Linear(hidden, d_state, bias=False)` (orthogonal init)
  - `W_addr`: `nn.Linear(hidden, d_state, bias=False)` (orthogonal init; archive address projection)
  - `W_addr_write`: if `tie_addr=True`, aliases/uses `W_addr`; if `tie_addr=False`, separate `nn.Linear(hidden, d_state, bias=False)` initialized identically to `W_addr` (ablation of tied vs untied address basis!)
  - `k_res`, `v_res`: `Linear(hidden, 64, bias=False) -> SiLU -> Linear(64, d_state, bias=False)` (last layer zero-init)
  - `gate_net`: `Linear(hidden, 64, bias=False) -> SiLU -> Linear(64, 1, bias=False)` + `gate_bias = Parameter(init_bias)`
  - `q_pool`: `nn.Linear(hidden, 1, bias=False)`
  - `q_res`: `Linear(hidden, 64, bias=False) -> SiLU -> Linear(64, d_state, bias=False)` (last layer zero-init)
  - `log_scale`: `Parameter(math.log(16.0))`
  - `static_q`: `nn.Linear(d_state, d_state, bias=False)` (zero-init, used only by `c0_static`)
- **Arm-Specific Extra Modules** (constructed AFTER all shared modules so shared init is invariant!):
  - `c0_static`: `M = 0`, reads `r = self.static_q(q_hat)` (zero dynamic state!).
  - `query_blind`: Uses `a4_wy` writer (`M`), BUT replaces entity-conditioned `q_hat` with a learned constant normalized vector `q_const = Parameter(e_0)` (completely ignores `q_h12`! Tests single-update shortcut).
  - `slot_memory`: Simple learned fixed-slot associative memory (`n_slots = 8` slots of key/value pairs `(K_slot, V_slot)` in `R^{n_slots x d_state}`): at each token chunk (or per-token soft write via `slot_logits = K_slot @ k_t / sqrt(d)` -> soft EMA overwrite `V_slot <- (1 - w) * V_slot + w * v_t`, `K_slot <- normalize((1 - w) * K_slot + w * k_t)` with write gate `alpha_t` from shared `gate_net`, read via `softmax(K_slot @ q_hat / sqrt(d)) @ V_slot`). Must be fully differentiable, causal, chunk-checkpointed for 4K/16K, and parameter-matched!
  - `a2_gdn`: Adds `decay_net` (`Linear(hidden, 32, bias=False) -> SiLU -> Linear(32, 1, bias=False)`) + `decay_bias = Parameter(gdn_decay_bias)`, runs **`exact_gdn_chunk_wy`**.
  - `a4_wy`: Token-level `core.mode_w_chunk_wy` (`rho=1`, zero passive decay, `max_frob_norm=16.0`).
  - `a4_innov`: Same as `a4_wy` PLUS `self.stats = nn.Linear(3, 1, bias=False)` (zero-init) taking pre-chunk ReMapKV statistics `[f_sup_diag, s_resp, delta_innov]` (`core.diagonal_support`, `pred.norm`, `core.guarded_directional_innovation`).
  - `a3_residual`: Uses the EXACT same `a4_wy` writer (`M`) and archive `W_addr`, EXCEPT instead of direct address readout `r = M q_hat` scoring pages, injects the state read back into the standalone query hidden state BEFORE the final address projection:
    - `q_pooled = sum(softmax(q_pool(hq)) * hq)` (shape `(B, H)`)
    - `q_hat = signed_norm(W_ent(q_pooled) + q_res(q_pooled))`
    - `r_mem = (M @ q_hat.unsqueeze(-1)).squeeze(-1)` (shape `(B, D)`)
    - `q_resid = _rmsnorm(q_pooled + self.res_up(r_mem))` where `res_up: Linear(d_state, hidden, bias=False)` (matched bottleneck/scale, zero-init or small init `1e-2` — use `res_up = Sequential(Linear(d_state, 64, bias=False), SiLU(), Linear(64, hidden, bias=False))` OR `Linear(d_state, hidden, bias=False)` with parameter parity documented!)
    - `r = self.W_addr(q_resid)` (projecting the perturbed residual query through `W_addr` into page-address space!).
    - **Wait**: Also ensure `a3_residual` responds to `zero_state=True` (sets `r_mem = 0`) cleanly!
- **Read Normalization & Diagnostics**:
  - If `normalize_read=True`: `r_score = r / r.norm(dim=-1, keepdim=True).clamp_min(1e-6)` (for `c0_static`, if `||r|| < 1e-6`, keep zero).
  - `score_pages(..., return_read_norm=False)`: when `score_mode == "lse"`, `page_sim = 0.08 * logsumexp(pages_tok / 0.08, dim=-1)`; when `score_mode == "amax"`, `page_sim = pages_tok.amax(dim=-1)`. Always masks page 0 (sink) and any `excluded_pages` (accepts single int or sequence of ints) to `-1e9`.
- **State-Cut Support (`build_state_with_cuts(writer_hidden, cut_positions: dict[str, int])`)**:
  - Evaluates the causal prefix scan AND snapshots the exact state at arbitrary token boundaries `cut_positions` (e.g., `{"M_I": init_end, "M_B": dir_start, "M_D": dir_end, "M_F": T}`), cleanly splitting chunk boundaries at cut indices so `M_cut` is **exact to the token** (zero off-by-chunk leakage! E.g. if a cut falls mid-chunk, split that chunk `[cs:cut]` and `[cut:ce]`!).
  - Verify by unit test: (i) `cuts["M_F"]` equals `build_state(writer_hidden)` within `1e-5` (FP32) / `1e-12` (FP64), and (ii) mutating any token `>= cut_pos` causes **0.0** bitwise change in `cuts[name]`!
- **Master Init Sharing & Fingerprinting**:
  - `SHARED_PREFIXES = ("W_ent", "W_addr", "k_res", "v_res", "gate_net", "gate_bias", "q_pool", "q_res", "log_scale", "static_q")`
  - `copy_shared_init(src_router, dst_router)` copies every matching shared parameter tensor verbatim.
  - `shared_init_sha256(router)` returns SHA-256 hex digest over the shared parameter tensors so logs prove bitwise-identical shared init across arms!
  - `param_count_breakdown(router)` returns `{"total": ..., "shared": ..., "arm_extra": ...}`.

---

### 2. `remapkv/regime2/nope_router_runner.py`

Implement a clean, fast, self-contained CLI runner supporting ALL Turn-11 Stages A/B/C/D!

#### 2.1 Split-Disjoint Broad Vocabulary & Exchangeable Template Manifest
- Build deterministic, exported, SHA-256 hashed manifests for `train`, `dev`, `test`:
  - `dev` and `test` **entities, vaults, containers, and directive verbs** MUST remain **100% identical** to `stage0a_benchmark._SPLITS / _VAULTS / _VERBS` (`dev`: `Gold..Granite`, `Air..West`, `Locker`, `selects/rejects, approves/declines`; `test`: `Fox..Elephant`, `Azure..Wood`, `Vault`, `chooses/ignores, trusts/blocks`).
  - `train` broad pools: ~120 single-token projects, ~190 single-token vaults, ~10 single-token containers, ~12 single-token positive/negative verb pairs — programmatically asserted **100% token-ID and string disjoint** from `dev`, `test`, and all filler/header/question words!
- **Exchangeable Initial-Binding Templates (`R1`)**:
  - 10 split-disjoint paraphrase families (`train`: 8 families; `dev`: 2 unseen families; `test`: 2 unseen families), where BOTH projects use the **EXACT SAME phrasing** inside each family (ZERO `"initially used"` vs `"officially uses"` role shortcut!), e.g.:
    - `train` families (8):
      1. `"Registry note: Project {a} uses {c} {va}. Project {b} uses {c} {vb}.\n"`
      2. `"Baseline map: Project {a} holds {c} {va}. Project {b} holds {c} {vb}.\n"`
      3. `"File entry: Project {a} keeps {c} {va}. Project {b} keeps {c} {vb}.\n"`
      4. `"Log start: Project {a} tracks {c} {va}. Project {b} tracks {c} {vb}.\n"`
      5. `"Archive index: Project {a} links {c} {va}. Project {b} links {c} {vb}.\n"`
      6. `"Status table: Project {a} owns {c} {va}. Project {b} owns {c} {vb}.\n"`
      7. `"Record sheet: Project {a} reads {c} {va}. Project {b} reads {c} {vb}.\n"`
      8. `"Current list: Project {a} runs {c} {va}. Project {b} runs {c} {vb}.\n"`
    - `dev` unseen families (2):
      1. `"Opening log: Project {a} references {c} {va}. Project {b} references {c} {vb}.\n"`
      2. `"Roster entry: Project {a} accesses {c} {va}. Project {b} accesses {c} {vb}.\n"`
    - `test` unseen families (2):
      1. `"Starting index: Project {a} follows {c} {va}. Project {b} follows {c} {vb}.\n"`
      2. `"Master ledger: Project {a} queries {c} {va}. Project {b} queries {c} {vb}.\n"`
  - And randomize order (`(target, unrelated)` vs `(unrelated, target)` 50/50) so neither order nor wording leaks which project gets updated!
  - Implement `make_exchangeable_pair(tok, seq_len, split, seed, index, ...)` returning a standard `bench.Pair` (passing ALL `prefill_evicted_pair` and `rebind_archive_payloads` assertions seamlessly!). Also support `--protocol legacy` (exact original `bench.make_pair` for legacy reporting!).

#### 2.2 Crossed-Update 3-Entity Challenge (`R2`)
Implement `make_crossed_quartet(tok, seq_len, split, seed, index, ...)`:
- 3 distinct projects `(P0, P1, P2)` with 3-clause exchangeable initial bindings on `init_page`:
  - `P0 -> v0_init`, `P1 -> v1_init`, `P2 -> v2_init` (all 3 projects use identical phrasing; order randomized across 6 permutations!).
- 9 archive records (3 candidate vaults for `P0`, 3 for `P1`, 3 for `P2`, on distinct pages `< init_page`).
- **Two separate remote directive pages** (`dir_page_0` and `dir_page_1`, both strictly between `init_page` and `local_window`, randomized order whether `P0` or `P1` updates first!):
  - `P0` updates to `v0_ctrl` (state 0) or `v0_rev` (state 1), rejecting a distractor vault.
  - `P1` updates to `v1_ctrl` (state 0) or `v1_rev` (state 1), rejecting a distractor vault.
  - `P2` receives **NO update** (remains at `v2_init`).
- Forms a **2×2 quartet of 4 worlds**: `(0,0), (1,0), (0,1), (1,1)`:
  - Neutral decoder host replaces BOTH `dir_page_0` and `dir_page_1` with identical neutral filler (`excluded_pages = (dir_page_0, dir_page_1)`).
  - Redacted writer masks all 9 4-digit codes to `0000`, keeping pre-directive and post-directive hidden states bitwise identical across all 4 worlds!
  - Queries all 3 projects `(P0, P1, P2)` in each of the 4 worlds (12 queries/quartet!).
  - Reports: `crossed_p0_paired`, `crossed_p1_paired`, `crossed_both_targets_quartet` (all 4 worlds exact for BOTH `P0` and `P1`), `crossed_p2_unchanged`, `crossed_all3_quartet` (all 12 queries exact!), and compares against `query_blind` (which MUST fail `crossed_both_targets_quartet`!).

#### 2.3 Prompt-Only Single-Page Oracle Diagnostic (`--check-prompt-oracle`)
- Evaluates `n` pairs on `dev` (`seed 81`, 4K and optional 16K) comparing:
  1. Original prompt with single `gold_page` (`top_k=1`, directive & init excluded);
  2. Turn-11 §5.2 preregistered neutral instruction appended to the question:
     `"The retrieved record contains the active code for the requested project. Copy its four-digit code exactly. Output four digits only."`
- Records exact `paired / ctrl / rev / unrelated` AND a **complete error histogram** (counts of `"1234"`, stale code, other archive code, non-4-digit, other) so zero unverified claims remain!

#### 2.4 Full Training, Exact Metrics, State-Cut Diagnostics & Provenance Ledger
- **Separate RNG Namespaces**: Explicit independent `random.Random` seeds derived deterministically from `(seed, namespace)` for `cache`, `train_order`, `copy_reader`, `eval_4k`, `eval_16k`, `crossed`, and `rebind`!
- **RAM Cache + Epoch Shuffling Without Replacement**:
  - Extract `n_cache` distinct pairs once into CPU RAM, compute `cache_sha256` over metadata/gold-pages/entity-IDs, and shuffle a permutation of `0..n_cache-1` every epoch without replacement (logging exact `cache_usage_min / max / distinct_count`!).
  - Exact objective per world: `0.5 * ce_target + 0.5 * ce_unrelated + (lambda_sparse * alphas.mean() if arm != "c0_static" else 0.0)` — `lambda_sparse` applied **EXACTLY ONCE per world**!
  - Log **100-step moving-average train CE** (`ma100_ce`), plus **validation evaluation every 250 steps** on a small held-out val slice (`val_pairs`, separate from the reporting `eval_pairs`!), tracking `val_target_paired`, `val_unrelated`, `val_joint4`, and saving BOTH final (`step=steps`) AND best-val-joint checkpoint metrics!
- **Exact Evaluation & Anti-Cheat Assertions**:
  - Runtime `hash_prefix_kv` check BEFORE and AFTER evaluation (`prefix_kv_immutable == True`, fail-closed if violated!).
  - Runtime assertions that neutral host KV is bitwise identical across worlds, writer inputs contain zero answer codes, and `directive_page` never enters decoding.
  - Corrected metrics:
    - `route_paired`, `route_ctrl`, `route_rev`, `route_unrelated`, `route_joint4` ($J_i = T_i^{(0)} T_i^{(1)} U_i^{(0)} U_i^{(1)}$);
    - `route_zero`, `route_swap`, `route_pred_flips`, `route_pred_exchange_rate` (assert `== 1.0`!), **`route_genuine_donor_redirect`** (`p_swp != p_nat and p_swp == other.gold_page`);
    - Mean read norm `mean_read_norm` (`||r||`);
    - **4-Cut State Diagnostics (`M_I, M_B, M_D, M_F`)**: for every pair & world, compute unrelated top-1 accuracy AND unrelated margin $m_U(M) = \ell_{p_U}(M) - \max_{p \neq p_U} \ell_p(M)$ (mean, median, q10, negative rate)!
    - **Generation Endpoints** (`frozen_gen_*` AND `copy_gen_*` using shared stateless copy reader with recorded `copy_reader_sha256`, OR prompt-only reader if `--reader-mode prompt`):
      - `paired`, `ctrl`, `rev`, `unrelated`, `joint4`, `zero`, `swap`, `pred_exchange_rate`, **`genuine_donor_redirect`** (`gs != gn and gs == other_ans`);
      - **Conditional Fresh Rebinding Retention ($R_{\text{retain}}$)** for BOTH:
        1. `fixed_page_rebind_paired` & `fixed_page_rebind_retain` (rebind archive 4-digit codes, keep `p_nat` fixed — isolates copying!), AND
        2. `rerouted_rebind_paired` & `rerouted_rebind_retain` (rebind archive 4-digit codes, recompute archive addresses and reroute with frozen `M` — isolates end-to-end address stability!).
    - **Archive per-example records** (pair index, `gold_pages`, `p_nat`, `p_zero`, `p_swap`, `p_unrel`, `gen_nat`, `gen_swap`, `gen_fresh_fixed`, `gen_fresh_rerouted`, `m_U_cuts`) into a sibling `<stem>_examples.jsonl` so every McNemar / paired bootstrap test is 100% reproducible!

---

## Verification Requirements (Run & Report Exact Outputs!)
1. Run `pytest -q remapkv/tests/test_nope_router.py` (CPU AND CUDA if available) — **100% PASS**.
2. Verify existing test suite still passes (`pytest -q remapkv/tests/test_gate0_math.py`) and verify `git status --short` shows **ONLY** the 3 whitelisted files (`nope_router.py`, `nope_router_runner.py`, `test_nope_router.py`) and **ZERO** diffs in frozen files (`core.py`, `phase2_benchmark.py`, `rope_adapter.py`, `stage0a_benchmark.py`, `stage0a_runner.py`).
3. Run a 2-second offline `tiny` CLI smoke check of `nope_router_runner.py` exercising `--check-prompt-oracle`, `--protocol exchangeable`, `--crossed-eval`, and `--arms c0_static,query_blind,slot_memory,a2_gdn,a4_wy,a4_innov,a3_residual`, verifying the JSON + JSONL outputs parse cleanly and `prefix_kv_immutable == True`, `pred_exchange_rate == 1.0`, and `c0_static` `genuine_donor_redirect == 0.0`.
