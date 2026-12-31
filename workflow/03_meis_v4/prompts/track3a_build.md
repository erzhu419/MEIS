# Neon Surgical Harness Prompt — MEIS v4 Track 3A (Fig. 2 Continuous Radial PDE / Event-Clock Multi-Shell + `M1` Gate-3 Stress + *Aufhebung* Ring)

You are implementing **MEIS v4 Track 3A** on branch `v4/track3a-pde-m1` inside the isolated git worktree `/home/erzhu419/mine_code/MEIS/.meis_v4_wt_t3a`.
Respond strictly in **English**. Write clean, minimal, well-typed PyTorch code with concise English comments/docstrings.

## Hard File Whitelist & Frozen Boundaries
- **ONLY create/edit these 3 files**:
  1. `hegelkv/v4/track3a_pde_multishell.py`
  2. `hegelkv/v4/run_track3a.py`
  3. `hegelkv/tests/test_v4_track3a.py`
- **NEVER modify ANY other file** (especially `remapkv/`, `paper*/`, `phase*/`, `hegelkv/interface.py`, `hegelkv/__init__.py`, `hegelkv/modules/`, `hegelkv/quotient/`, `hegelkv/sota_bench/`, `hegelkv/executor.py`, `hegelkv/train_eval.py`, `hegelkv/r6_qwen_adapter.py`). Read and reuse math cleanly (`remapkv/core.py` for upper-triangular zero-gate-safe WY solve semantics).

## First: Inspect Existing Frozen Code (Read-Only)
Before coding, inspect:
- `remapkv/core.py` (exact upper-triangular zero-gate-safe chunk WY recurrence `mode_w_chunk_wy` & Frobenius stability bound)
- `hegelkv/modules/m1_hegel.py` and `hegelkv/modules/m1_vanilla.py` (what was slow & weak previously)
- `md/kv_cache_gemini_dialogue.md` lines 115–220 (Fig. 2 continuous radial spectrum PDE equations & event-driven clock)

## What To Build

### 1. `hegelkv/v4/track3a_pde_multishell.py`
Implement a **fast, vectorized, mathematically exact** continuous radial PDE multi-shell belief memory + matched baselines + the true **Gate-3 stress benchmark (`R2_Gate3_Stress`)**!

1. **Vectorized Exact Chunk-WY Multi-Shell Scan (`chunk_wy_multishell_scan`)**:
   - Logical sequential recurrence within chunk `c` of length `C` across `S` radial shells simultaneously (`shape [N, S, d, d]`):
     - Pre-chunk scalar damping per shell: `D_c[n, s] = 1 - lambda_s * mean_i(alpha[n, s, i])` (`lambda_s = 0` for pure event-frozen mode!).
     - Chronological sequential delta updates: `M^{(i)} = M^{(i-1)} + alpha[i] * (v[i] - M^{(i-1)} k[i]) k[i]^T` (`||k[i]||_2 <= 1, ||v[i]||_2 <= 1, alpha[i] in [0, 1]`).
     - Exact upper-triangular solve: `E_c (I + U_c A_c) = (V_c - D_c M_{c-1} K_c) A_c`, `M_c = D_c M_{c-1} + E_c K_c^T`, where `U_c = triu(K_c^T K_c, 1)` and `A_c = diag(alpha)`.
     - **CRITICAL ZERO-GATE INVARIANCE**: When ALL `alpha[n, s, :] == 0` in chunk `c`, the output `M_c[n, s]` MUST be **bitwise identical** to `M_{c-1}[n, s]` (use an explicit `active_mask = (alpha.sum(-1) > 0)` skip / `torch.where` so floating-point roundoff from multiplying/adding zero never mutates `M`!).
     - Compute triangular solve in FP64 when input is FP64 (for `<1e-10` verification) and FP32 otherwise (no AMP autocast inside the solve!). Batch across `[N * S, C, C]` — **ZERO Python token loop inside a chunk**!
     - Optional Frobenius ball projection (`b_max`) for `lambda_s == 0` stability.

2. **`ContinuousRadialPDEMemory(nn.Module)` (`S in {1, 2, 4, 8}`)**:
   - **Continuous Log-Spaced Timescale Spectrum (Fig. 2)**:
     - `tau_s = tau_min * (tau_max / tau_min) ** (s / max(1, S - 1))` (learnable `log_tau_min, log_tau_max`, monotonic!).
     - **Monotonic Radial Penetration Threshold**: `theta_s = clamp(theta_0 + c_pen * log(tau_s / tau_1), 0.0, 0.95)`.
     - **Decoupled Gentle Step Damping**: `eta_s = clamp(eta_0 * (tau_s / tau_1) ** (-gamma_damp), 0.05, 1.0)`.
     - **Hard-Zero Deadzone Event Gate**: `p_t^{(s)} = sigmoid(gate_logit_t^{(s)})`, `g_t^{(s)} = clamp((p_t^{(s)} - theta_s) / (1 - theta_s), 0, 1)`, `alpha_t^{(s)} = eta_s * g_t^{(s)}`. (Notice: whenever `p_t^{(s)} <= theta_s`, `alpha_t^{(s)} == 0.0` *identically*, giving exact clock-time freeze!)
   - **Two-Signal Epistemic Input (No Cold-Start Deadlock)**:
     - Feed separated key-support familiarity `f_sup` (per-shell low-cost diagonal/sketch running support OR full Gram Cholesky within chunk/shell — track exact `G` state cleanly in FP32 with Cholesky `solve` or document exact support formula!), response strength `||M k||_2`, and guarded directional innovation `delta = 0.5 * (1 - cos(M k, v))` (0 when `min(||M k||, ||v||) < 1e-6`).
     - Maintain explicit **event-time clock** `event_clock[n, s] = sum_{i<=t} g_i^{(s)}` logged in telemetry so we directly test filler invariance!
   - **Evidence-Gated Bottom-Up Consolidation (`no_salience: bool = False`)**:
     - Track per-key/slot support count `N_t` (using cosine-similarity accumulation over recent bindings / Gram support projection — purely evidence-driven!). Promote persistent, uncontradicted bindings inward (`s -> s+1`) only when `N_t >= consolidate_min` (e.g., `2` distinct confirmations or repeated support!).
     - When `no_salience=True`, strictly forbid feeding raw token surface embeddings into the core-shell gate logit (the core gate sees ONLY epistemic signals `f_sup`, `s_resp`, `delta`, `N_t`, and structural cue-free change signals — proving zero template shortcut!).
   - **Bounded Top-Down Conditioning (Fig. 1 Spokes)**:
     - Read coarsest-to-finest: `r_s = M^{(s)} z_s`, updating next finer query via `z_{s-1} = Norm_{eps=0.25}(q_hat + gamma_s * tanh(P_s r_s))` (safe floor `eps_floor = 0.25` bounding Jacobian strictly!).
     - Also compute query-adaptive radial mixing `w_t = softmax(W_mix q_hat)` over all `S` shells for the final readout `o_inner`.
   - ***Aufhebung* Limiting-Case Ring (`K_lim = 4`, `use_aufhebung: bool = True`)**:
     - Stores up to `K_lim` superseded deepest-core states `M_arch[n, slot, d, d]` paired with a lightweight scope-guard key `k_scope[n, slot, d]` (context summary of the regime at archive time) and `valid[n, slot]`.
     - When a high-conflict regime flip writes to the deepest shell `M^{(S-1)}`, archive the pre-overwrite state `(M_prev, regime_key_prev)` into the ring (round-robin or lowest-recency slot, never overwriting an active matching slot without conflict!).
     - At read time, compute scope match scores between current query/regime context and `[active core, archived slot 0..K_lim-1]` (hard-gated / soft-weighted recall with a straight-through switch during training!), allowing **1-hop recovery of `Regime A`** after `4K-8K` churn and `Regime B`!

3. **Exact Matched Baselines / Arms** (`build_track3a_model(arm, cfg)`):
   All arms share the EXACT same token encoder, embedding width, head dim, optimizer, readout head, and parameter-budget logging:
   - `a4_single_shell`: `S=1`, event-gated WY delta memory, no *Aufhebung* (matched baseline!).
   - `cms_periodic_clock`: `S=4`, **fixed periodic clock update/decay** (Nested Learning / CMS style: shell `s` updates on schedule `t mod C_s == 0` with learned magnitude + clock decay, NO deadzone event freeze!).
   - `pde_4shell_no_aufhebung`: `S=4`, full continuous radial PDE event-clock + top-down conditioning + consolidation, `use_aufhebung=False`.
   - `pde_4shell_aufhebung`: `S=4`, full Fig. 2 PDE + `use_aufhebung=True` (`K_lim=4`).
   - `pde_8shell_aufhebung`: `S=8`, finer continuous radial spectrum + `use_aufhebung=True` (`K_lim=4`).
   - `pde_4shell_nosalience`: `S=4`, `use_aufhebung=True`, `no_salience=True` (strict anti-shortcut ablation!).

4. **True Gate-3 Stress Benchmark (`R2_Gate3_Stress`)**:
   Self-contained synthetic raw-token benchmark generator (`sample_gate3_batch(split, seq_len, batch_size, seed, slice_name=...)`) where **every episode is a sequence of structured token events** (rule updates, local noisy entity updates, filler chunks, regime markers, and held-out probes — NO oracle labels in tokens or inputs!):
   - **`global_plus_churn`**:
     - `G=4` global rule slots (`rule_k -> class_v`, values in `0..15`) established early; followed by `N_churn` (`50` at 4K, `200` at 16K, `400` at 32K!) noisy high-frequency local entity overrides (`ent_j -> val_v`, disjoint entity IDs from global rules) interleaved with irrelevant boilerplate filler chunks!
     - Test probes ask for **global rules** (must survive 200-400 churn updates & 32K filler!).
     - Also measure **event-clock invariance gap**: accuracy at `4K` vs `16K` vs `32K` (zero-shot filler scaling!).
   - **`regime_return_aufhebung`**:
     - Establish **Regime A** (a set of 4 global rule mappings) + cue token pattern `CUE_A`;
     - Run `1K-4K` tokens of noisy churn + filler;
     - Switch to **Regime B** (distinct global rule mappings replacing A on the same keys!) + cue `CUE_B`;
     - Run `1K-4K` tokens of noisy churn + filler;
     - Emit cue returning to **Regime A** (`CUE_A`, with ZERO re-statement of Regime A's 4 rule values — the model MUST recall archived Regime A from memory!).
     - Probe all 4 rules (target = Regime A's original values!). Include matched `stay_in_B` control probes so a model that just memorizes A blindly gets punished!
   - **`no_salience_conflict`**:
     - Global rules and local noisy updates use the **EXACT same surface phrasing template** (NO `GLOBAL` token, NO position shortcut!). Global rules are distinguished **ONLY** by repeated multi-step evidence confirmation (`>= 3` consistent observations across the sequence), whereas local churn appears once and conflicts!
   - **`collateral_unrelated`**:
     - Unrelated core facts written early that are NEVER contradicted by Regime B or local churn — measures `D_collateral` (must remain intact, accuracy degradation `~0%`)!
   - **Ensure balanced `train / dev / test` splits** with fresh randomized entity/rule/value/cue permutations every episode (zero memorization possible; chance = `1/16 = 6.25%`!).
   - Let `R2_Gate3_Stress` train cleanly at `seq_len=4096` (or curriculum `1024 -> 4096`) and evaluate zero-shot at **`4096`, `16384`, and `32768`**!

### 2. `hegelkv/v4/run_track3a.py`
Clean standalone CLI runner:
- `--arm {a4_single_shell, cms_periodic_clock, pde_4shell_no_aufhebung, pde_4shell_aufhebung, pde_8shell_aufhebung, pde_4shell_nosalience}`
- `--seed`, `--steps`, `--batch-size`, `--lr`, `--grad-clip`, `--chunk-size`, `--d-model`, `--d-state`
- `--train-len` (default `4096`), `--eval-lens 4096 16384 32768`, `--eval-episodes 256`
- `--device`, `--amp`, `--output-json` (atomic JSON, `allow_nan=False`)
- Logs per length and per slice: `overall_acc`, `global_plus_churn_acc`, `local_churn_acc`, `regime_return_aufhebung_acc`, `stay_in_b_acc`, `no_salience_conflict_acc`, `collateral_unrelated_acc`, `event_clock_mean_per_shell`, `gate_active_rate_per_shell`, `aufhebung_archive_count`, `aufhebung_recall_rate`, `filler_drift_4k_to_32k`, `param_count`, `train_sec`, `eval_sec`, `peak_vram_bytes`.

### 3. `hegelkv/tests/test_v4_track3a.py`
Thorough pytest suite:
1. `test_chunk_wy_multishell_parity`: Verify batched `chunk_wy_multishell_scan` vs explicit sequential Python reference loop across `S in {1, 2, 4, 8}` with mixed zero/nonzero gates and repeated keys: FP64 max abs err `< 1e-10`, FP32 max abs err `< 1e-5`.
2. `test_zero_gate_bitwise_clock_invariance`: Insert `1,000` zero-gate filler chunks and assert every shell state `M^{(s)}` is **bitwise identical** (`torch.equal`) to before filler, and `event_clock` increased by `0.0`.
3. `test_bounded_top_down_jacobian_floor`: Verify top-down conditioning denominator floor `>= 0.25` and finite Jacobian norm even under extreme opposite inputs `q_hat + gamma * tanh(...) == 0`.
4. `test_aufhebung_archive_and_restore`: Verify archiving a superseded state, overwriting active core with Regime B, and recalling Regime A matches original Regime A state accurately.
5. `test_no_salience_blocks_surface_shortcuts`: Verify `no_salience=True` produces zero gate difference when swapping surface cue tokens while keeping epistemic signals identical.
6. `test_all_arms_forward_backward_smoke`: Tiny CPU forward + backward + loss + zero-NaN check + gradient flow across ALL `S` shells for all 6 arms, plus `R2_Gate3_Stress` split/chance/causality checks.

## Verification Before Finishing
1. Run `pytest -q hegelkv/tests/test_v4_track3a.py` and verify ALL pass.
2. Run a tiny CLI smoke of `run_track3a.py` (`--steps 4 --train-len 512 --eval-lens 512 1024 --eval-episodes 8`) for `a4_single_shell` and `pde_4shell_aufhebung` to `/tmp/t3a_smoke_*.json` (verify valid JSON, no NaN, clean up `/tmp`).
3. Confirm `git status --short` shows ONLY the 3 whitelisted files.
4. Commit cleanly on `v4/track3a-pde-m1` with message `v4(track3a): add vectorized radial PDE multi-shell memory, Aufhebung ring, and Gate-3 stress suite`.
5. Print a concise summary of files created, test results, and commit SHA.
