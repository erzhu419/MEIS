# Neon Surgical Harness Prompt — Regime 2 Stage 0A Foundation (`Qwen2.5-1.5B-Instruct` Pre-Norm Pre-RoPE Adapter & Controlled NL Counterfactual Harness)

Please respond strictly in **English**.

## 1. Context & Goal
Turn-7 adversarial review (`workflow/03_diagnosis/batch_005_turn6_confirm_5seed/07_web_turn7_diagnosis.md`) formally ratified Conditional-Scope `GATE2_CONFIRMED_PASS` and authorized **Regime 2 Stage 0** on frozen **`Qwen2.5-1.5B-Instruct`** (`28` layers, `d=1536`, `12` Q heads, `2` KV heads, `d_h=128`, `32,768` context, RoPE).

Build the clean, self-contained, thoroughly tested **`remapkv/regime2/`** package implementing the exact Turn-7 §3–§4.1 blueprint so we can immediately run a real-model 1-item canary and Stage 0A (`4K` & `16K`, `3` seeds) on `jtl110gpu2` / `jtl110gpu` (`12 GB RTX 3080 Ti`, `torch 2.5.1+cu121`, `transformers 4.57.6`, local weights at `/home/erzhu419/models/Qwen2.5-1.5B-Instruct`).

## 2. File Whitelist & Hard Invariants
- **ALLOWED to create ONLY**:
  - `remapkv/regime2/__init__.py`
  - `remapkv/regime2/rope_adapter.py`
  - `remapkv/regime2/stage0a_benchmark.py`
  - `remapkv/regime2/stage0a_runner.py`
  - `remapkv/tests/test_regime2_stage0.py`
- **STRICTLY FORBIDDEN to modify**:
  - ANY existing file in `remapkv/` (`core.py`, `triton_scans.py`, `phase2_benchmark.py`, `phase2_models.py`, `phase2_experiment.py`, `scripts/*`, existing tests)
  - ANY frozen MEIS v1 directory or archived ledger under `remapkv/runs/`

## 3. Exact Technical Specifications (Turn-7 §3–§4.1)

### 3.1 `remapkv/regime2/rope_adapter.py` — Frozen Qwen2.5 Backbone, Pre-Norm Pre-RoPE Query Injection & 7 Matched Arms
1. **Backbone & Cache Immutability Contract**:
   - Load any HuggingFace `Qwen2ForCausalLM` (`Qwen2.5-1.5B-Instruct` in production, or a tiny synthetic `Qwen2Config` in unit tests). Freeze 100% of backbone parameters (`requires_grad=False`).
   - Support two-phase forward:
     - **Phase 1 (Frozen Prefix Prefill)**: Run frozen backbone over prefix tokens `[0:prefix_len]` to obtain immutable `prefix_kv` across ALL layers (`DynamicCache` or explicit `(k_cache, v_cache)` tensors per layer) PLUS the frozen writer layer's hidden states (default zero-based layer `12`, configurable for tiny test models).
     - Compute and expose `hash_prefix_kv(prefix_kv)` — exact SHA-256 across every layer's prefix key and value tensors (`[:, :, :prefix_len, :]`). Every adapted forward MUST assert (when verification is enabled) that `hash_prefix_kv` before == after (**exact bitwise zero mutation of historical prefix KV**). Newly appended online question/generated KV evolves normally.
2. **Causal Single-State Associative Writer (`32×32` FP32 State `(M, G)`)**:
   - Input: frozen layer-`writer_layer` (`12` for 28L Qwen2.5) pre-question prefix hidden states ONLY.
   - Schedule: fixed `32`-token blocks with final partial block flushed; strictly causal (zero answer labels, evidence IDs, future question tokens, or oracle indicators enter writes!).
   - State: one shared `32×32` FP32 associative matrix `M` plus Gram/support statistics `G` (using the exact `remapkv.core` deadzone gate `tau=0.4` & radial projection `R` / editable associative update semantics, generalized cleanly to FP32 `32×32` multi-head or shared state — keep FP32 math inside the state update even when the frozen backbone runs in BF16!).
   - Freeze the completed prefix state `(M, G)` during question/answer processing (Turn-7 §3.3).
3. **Exact Pre-Norm Pre-RoPE Query Injection (Turn-7 §3.2)**:
   - Adapted layers: zero-based **`(12, 16, 20, 24)`** for 28-layer Qwen2.5 (configurable tuple for tiny test configs).
   - For each adapted layer $\ell$ on uncached question & generated tokens:
     $$q^0_{\ell,t} = W^Q_\ell h_{\ell,t} + b^Q_\ell, \qquad \Delta q_{\ell,t} = \gamma_{\ell,t} P_\ell M_{t^-} \hat{q}_{\ell,t}, \qquad \tilde{q}_{\ell,t} = R_t N_Q(q^0_{\ell,t} + \Delta q_{\ell,t})$$
     while preserving cached keys $k^{\text{cache}}_{\ell,j} = R_j N_K(W^K_\ell h_{\ell,j} + b^K_\ell)$ identically!
   - **Zero-Adapter Equivalence**: Initialize output projection $P_\ell$ (or output scale) to exact zero and read/write factors nonzero so Step-0 adapted logits match the frozen backbone (`max_abs_diff <= 1e-5` in FP32, `<= 1e-2` in BF16).
   - Note: implement clean, exact attention execution for adapted/sparse layers using Qwen2's own `rotary_emb`, `q_proj`, `k_proj`, `v_proj`, `o_proj`, `num_key_value_groups`, and optional `q_norm`/`k_norm`. **CRITICAL CROSS-VERSION COMPATIBILITY**: local WSL runs `torch 2.8.0+cu128 + transformers 5.10.1` while cluster `jtl110gpu2` runs `torch 2.5.1+cu121 + transformers 4.57.6`. Keep `rope_adapter.py` 100% compatible with BOTH `transformers 4.57.x` and `transformers 5.x` (e.g., extract `(k_cache, v_cache)` tensors via a small version-agnostic helper supporting `DynamicCache.layers`, `DynamicCache.key_cache`/`value_cache`, and legacy tuple caches; call `rotary_emb(value_states, position_ids)` cleanly; and avoid private version-specific HF cache internals!).
4. **Unified Rotary-Space Sparse Routing Contract (Turn-7 §3.3)**:
   - Page size `64` tokens, remote selection top-`4` pages per KV group (`K=4`), local window `512` tokens (configurable for tiny tests).
   - Exact diagnostic score over all cached prefix keys:
     $$s_{h,j} = \frac{\tilde{q}_{t,h}^\top k^{\text{cache}}_{j,g(h)}}{\sqrt{d_h}}, \qquad S_{g,b} = \max_{\substack{h:g(h)=g \\ j \in b}} s_{h,j}$$
   - Select top-`K` remote pages per KV group, deduplicate any overlap with the `512`-token local window (plus causal online question/generated tokens), and normalize softmax attention jointly over the union of selected remote + local + online tokens.
   - Return **differentiable pre-selection page scores** $S_{g,b}$ (shape `[B, n_kv_groups, T_q, num_pages]`) so routing loss $\mathcal{L}_{\text{route}}$ receives clean gradients across ALL comparable sparse readers!
   - Also support an `oracle_pages` argument ONLY for the Stage 0A **oracle-evidence reader competence verification** (`>= 85%` gate; NEVER used in normal training/evaluation!).
5. **All 7 Matched Stage 0A Arms (`ARM_NAMES`)**:
   - `dense_frozen`: Frozen dense backbone (no sparse mask, no adapter).
   - `sparse_frozen`: Frozen fixed-budget sparse reader (`page=64, topK=4, local=512`, no adapter).
   - `attuner_qlora`: **ATTUNER-style matched static Q-LoRA** injecting a low-rank query delta $\Delta q_{\ell,t} = B_\ell A_\ell h_{\ell,t}$ pre-norm pre-RoPE on the exact same adapted layers `(12, 16, 20, 24)` and same sparse budget.
   - `residual_recurrent`: **Matched A3-style Recurrent Residual Adapter** using the EXACT same causal editable `(M, G)` writer & block schedule as `remapkv`, injecting its zero-initialized residual delta into the **shared residual stream BEFORE `input_layernorm`** on adapted layers `(12, 16, 20, 24)` so downstream attention (Q/K/V) AND MLP genuinely consume the perturbed residual stream!
   - `gdn_residual`: **Matched A2-style GDN Residual Adapter** using a gated delta-net recurrent state (`S_t = a_t S_{t-1} + beta_t (v_t - a_t S_{t-1} k_t) k_t^T`) over the same frozen layer-12 prefix hidden states, injecting into the shared residual stream BEFORE `input_layernorm` on adapted layers `(12, 16, 20, 24)`.
   - `remapkv`: **Proposed Single-State ReMapKV** (causal editable `(M, G)` writer → pre-norm pre-RoPE query side-channel on adapted layers `(12, 16, 20, 24)`).
   - **State-dependence inference modes** on `remapkv` (`state_override="zero"` or `state_override=donor_state`): zero-state or donor-state swap keeping host `prefix_kv` fixed!
   - **Strict `±8%` Resource Parity**: Provide `adapter_resource_profile()` returning exact `trainable_params` and `estimated_adapter_flops_per_token`, and choose default hidden/rank dimensions for `attuner_qlora`, `residual_recurrent`, `gdn_residual`, and `remapkv` on `Qwen2.5-1.5B-Instruct` (and tiny test configs) so ALL FOUR trainable arms lie within **`±8%`** of `remapkv` in BOTH `trainable_params` and `estimated_adapter_flops_per_token`!

### 3.2 `remapkv/regime2/stage0a_benchmark.py` — Controlled Natural-Language Counterfactual Transfer Benchmark (Turn-7 §4.1)
1. **Counterfactual Pair Construction (`control_doc`, `revision_doc`)**:
   - Parameterized by `seq_len` (`4096` or `16384` tokens, or small `256–512` for unit tests), `tokenizer`, `split` (`train`, `dev`, `test`), and deterministic `seed`.
   - Strictly disjoint entity names, slot/relation templates, and non-memorizable synthetic payloads (e.g., fresh 4-character uppercase alphanumeric codes like `K7Q2` / `M4V9`, verified single- or fixed-token-length with `tokenizer`) across `train` vs `dev` vs `test` splits!
   - **Identical Immutable Archive Prefix**: Both `control_doc` and `revision_doc` share the exact same archive prefix containing:
     - Two candidate records for target entity/key (e.g., `Archive Record [A1]: Vault alpha-record for <Entity> stores access code <CODE_1>.` and `Archive Record [B2]: Vault beta-record for <Entity> stores access code <CODE_2>.`), plus distractor entity records and natural-language filler paragraphs padded cleanly to exact target prefix length;
     - Balanced record order (`A1` before `B2` vs `B2` before `A1`), balanced update recency, natural-language paraphrases, and sham/rejected updates (hypothetical/quoted/rumor clauses that do NOT change the active record).
   - **Revision Suffix (Pointer-Only Update, ZERO Payload Leakage!)**:
     - `control_doc` has a benign neutral continuation (or sham update) so `<CODE_1>` remains current.
     - `revision_doc` contains a valid natural-language pointer update designating record `[B2]` as active for `<Entity>` **WITHOUT ever mentioning `<CODE_1>` or `<CODE_2>`**! (Assert programmatically that neither payload string appears anywhere in the post-archive suffix!)
   - **Identical Question Suffix** across both worlds (asking for the current access code of `<Entity>`), PLUS **unrelated preservation queries** (querying an unrevised entity whose answer must not degrade!).
   - **Metadata Returned (for evaluation & routing supervision ONLY — NEVER fed to writer!)**: exact gold answer string/token IDs, stale answer string/token IDs, exact page indices (`gold_page`, `stale_page`) for both worlds, archive length, retrieval distance, and absolute query position!
   - **Built-in Diagnostic Generators**:
     1. `strip_evidence_payloads(pair)`: replaces both candidate payloads in the archive before prefill to verify evidence dependence (accuracy must collapse to near chance!);
     2. `swap_archive_payloads(pair)`: exchanges `<CODE_1>` and `<CODE_2>` inside the archive while keeping the pointer-update text identical, verifying answers track the selected archived evidence;
     3. `shift_position_ids`: helper for position-translation testing (uniformly shifting native `position_ids` by `delta_pos` while preserving content and relative distance!).

### 3.3 `remapkv/regime2/stage0a_runner.py` — Training, Verification & Stage-0A Kill-Switch Runner
1. **Training Objective (Turn-7 §3.4 Anti-Zero-KL Trap)**:
   $$\mathcal{L} = \mathcal{L}_{\text{answer}} + \lambda_{\text{KL}} \mathcal{L}_{\text{KL}} + \lambda_{\text{route}} \mathcal{L}_{\text{route}}$$
   - $\mathcal{L}_{\text{answer}}$: cross-entropy on the exact answer tokens;
   - $\mathcal{L}_{\text{KL}}$: optional response-distribution KL against the frozen dense teacher (`lambda_kl`, default `0.25` on sparse arms where student differs from dense teacher, `0.0` if disabled);
   - $\mathcal{L}_{\text{route}}$: cross-entropy on differentiable pre-selection page scores $S_{g,b}$ toward the gold evidence page (`lambda_route`, default `0.5`, applied uniformly to ALL comparable sparse adapters `attuner_qlora`, `residual_recurrent`, `gdn_residual`, `remapkv`!).
   - Clean gradient checkpointing / low-VRAM execution: frozen prefix prefill runs under `torch.no_grad()`, so backward ONLY differentiates through the lightweight online question tokens (`~32–64` tokens!) + the compact `32×32` causal writer state! That keeps peak VRAM comfortably `< 6–8 GB` on a 12 GB RTX 3080 Ti even at `16K` context!!
2. **CLI Modes**:
   - `--verify-only`: runs zero-adapter equivalence check, prefix KV SHA-256 immutability check, resource-parity `±8%` check, oracle-evidence competence check (`>= 85%`), evidence-removal check, and prints a structured JSON verification report!
   - `--smoke` / `--pilot`: trains selected arm(s) & seed(s) (`--model-path`, `--arm`, `--seed`, `--seq-len`, `--steps`, `--batch-size`, `--eval-pairs`, `--lr`, `--device`, `--dtype bf16|fp32`, `--out-json`), runs greedy decoding with identical answer budget on held-out pairs, evaluates paired exact accuracy (`both_worlds_exact`), `control_exact`, `revision_exact`, `stale_answer_rate`, `unrelated_degradation_pp`, `state_shuffle_delta` & `zero_state_delta` (for `remapkv`), distance/position-stratified accuracy, position-translation shift check, and exclusive-GPU timing breakdown (`prefill_ms`, `state_build_ms`, `decode_ms_per_tok`, `peak_vram_mb`).
   - Include `evaluate_stage0a_gate(reports)` implementing the exact Turn-7 §4.1 Stage 0A kill-switch table!

## 4. Verification Requirements (Run All Before Finishing)
1. Write fast, comprehensive tests in `remapkv/tests/test_regime2_stage0.py` (using a tiny synthetic `Qwen2Config` so it runs fast locally on CPU/CUDA without downloading weights):
   - Prefix KV SHA-256 exact immutability before/after forward for ALL 7 arms.
   - Zero-adapter Step-0 exact equivalence (`max_abs_diff <= 1e-5` in FP32) between frozen sparse/dense and untrained zero-init `remapkv`, `attuner_qlora`, `residual_recurrent`, `gdn_residual`.
   - Exact pre-RoPE leverage math check: verify $\Delta s_{t,j} = \Delta q_t^\top R_t^\top R_j k_j^0 / \sqrt{d_h}$ matches actual attention logit shift on a single head (`atol=1e-5`).
   - Causality test: perturbing question tokens NEVER alters prefix state `(M, G)`.
   - Resource parity test: on BOTH the tiny config AND real `Qwen2.5-1.5B-Instruct` config (`28L, d=1536, 12Q/2KV, d_h=128`), verify all 4 trainable adapters (`attuner_qlora`, `residual_recurrent`, `gdn_residual`, `remapkv`) are within `±8%` of `remapkv` in BOTH `trainable_params` and `estimated_adapter_flops_per_token`.
   - Backward gradient test: verify nonzero finite gradients on trainable adapter parameters under $\mathcal{L}_{\text{answer}} + \lambda_{\text{KL}}\mathcal{L}_{\text{KL}} + \lambda_{\text{route}}\mathcal{L}_{\text{route}}$ and strictly `None`/zero gradients on all frozen backbone parameters.
   - Stage 0A benchmark test: disjoint train/dev/test entities/payloads, zero payload string leakage in revision suffix, `strip_evidence_payloads` removes both payloads, `swap_archive_payloads` swaps them, and end-to-end 2-step `--smoke` run of `stage0a_runner.py` produces valid JSON!
2. Run BOTH:
   - `/usr/bin/python3 -m pytest -q remapkv/tests/test_regime2_stage0.py`
   - `/usr/bin/python3 -m pytest -q remapkv/tests/` (confirm ALL 414 existing tests STILL pass `100%`!)
3. Verify `sha256sum remapkv/phase2_benchmark.py` equals `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98` and zero modifications to any existing file!
4. Do NOT commit or push; return a crisp summary of files, parity profiles, and exact test results.
