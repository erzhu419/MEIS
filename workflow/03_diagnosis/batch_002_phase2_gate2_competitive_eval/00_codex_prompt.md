# Neon Surgical Harness Prompt — Batch 002: Stage-1 Phase II End-to-End 2-Block Competitive Evaluation (`A0 / A1 / A2 laNSA / A3 Residual / A4 ReMapKV / A7 Slot Resolver`)

Please respond entirely in **English**.

## 1. Mission & Strict Scope
Batch 001 (Gate 0 + Phase I Gate 1) passed independent forensic audit with `P0 = 0, P1 = 0` (`25597d1`). We now build **Phase II (Gate 2)** per `md/MEIS_v2_1_remapkv_plan.md` (§2.2, §3.1, §4.1–§4.4, §5) and `workflow/ROADMAP.md` — the **real end-to-end raw-token competitive showdown** between Single-State `ReMapKV` (`A4`) and all required baselines (`A0`, `A1`, `A2 laNSA`, `A3 Explicit Residual Control`, `A7 Equal-Capacity Slot Resolver`).

### Strict File Whitelist (ZERO Edits to Frozen MEIS v1 or Passing Batch 001 Core/Tests!)
- **Allowed to create**:
  - `remapkv/phase2_benchmark.py`
  - `remapkv/phase2_models.py`
  - `remapkv/phase2_experiment.py`
  - `remapkv/tests/test_phase2.py`
  - Smoke output JSON under `remapkv/runs/phase2_gate2/`
- **Do NOT modify**: `remapkv/core.py`, `remapkv/benchmark.py`, `remapkv/phase1_experiment.py`, `remapkv/tests/test_gate0_math.py`, `remapkv/tests/test_benchmark_phase1.py` (unless a tiny, strictly additive export in `remapkv/__init__.py` is needed — preserve 100% of existing 77/77 Batch 001 tests unchanged!).
- **STRICTLY FORBIDDEN**: Do NOT modify ANY frozen MEIS v1 files (`phase1_mvp/`..`phase5_evaluation/`, `paper*/`, `md/`, `reviews/`, `workflow/`).
- **HOLD Guard**: Do NOT implement 2nd concentric shell (`A5`/`A6`), Quest envelopes, 4-branch sufficiency fusion, fetch-skipping gate, Option B Frobenius score, or Regime 2 pretrained adaptation!

### Python / CUDA Environment
- `/usr/bin/python3` (`PyTorch 2.8.0+cu128`, CUDA on **NVIDIA RTX 4060 Laptop GPU, 8 GiB VRAM**).
- Keep GPU memory footprint well inside **8 GiB VRAM** at `seq_len = 4096` (and clean gradient checkpointing / chunking so `seq_len = 16384` also fits comfortably within 8 GiB VRAM!).

---

## 2. Exact Phase II Engineering Specification

### 2.1 `remapkv/phase2_benchmark.py` — End-to-End Raw Token Counterfactual Benchmark (ZERO Pre-Parsed IDs or Single-Token Spoilers!)
Build a clean, reproducible raw-token-ID generator outputting paired counterfactual episodes (`Control` vs. `Revision`) over discrete vocabulary `V = 512`:
- **Vocabulary Layout** (clean, non-overlapping):
  - `0..63`: structural/syntactic tokens (`PAD`, `REC_OPEN`, `REC_SEP`, `REC_CLOSE`, `BIND_OPEN`, `BIND_CLOSE`, `MOD_A0..A3`, `MOD_B0..B3`, `QUERY_OPEN`, `QUERY_CLOSE`, `LOCAL_TAG_OPEN`, `LOCAL_QUERY`, `RULE_OPEN`, `RULE_QUERY`, filler vocabulary tokens).
  - `64..127`: alias & entity tokens (64 tokens; train uses `64..111`, OOD uses `112..127`).
  - `128..191`: 2-token composite record-ID components (`64 * 64 = 4,096` unique record IDs — scales cleanly from 128 pages at 4K to 512+ pages at 16K with zero episode memorization!).
  - `192..255`: local-probe values (64 distinct classes for the concurrent residual-contention local-window task) & relation tokens.
  - `256..511`: **256 payload byte tokens** (4 consecutive tokens = full random 32-bit payload!).
- **Episode Structure (`seq_len = 4096` primary, `page_size = 16`, `num_pages = 128` -> 2,048 archive tokens + 2,048 post-archive stream tokens; at `seq_len = 16384`, scale `num_pages = 512` proportionally per Round-2 contract!)**:
  1. **Immutable Prefix Archive (`0 .. P*B - 1`)**: `P` shuffled pages of `B = 16` tokens each: `[REC_OPEN, ID_0, ID_1, REC_SEP, PAY_0, PAY_1, PAY_2, PAY_3, FILLER x 8]`. Identical across `Control` and `Revision` worlds!
  2. **Post-Archive Stream (`P*B .. L - 1`)**:
     - Random initial binding clauses for 8 active aliases + optional shared global rule, embedded inside realistic background distractor tokens (including distractor mentions of random aliases and record IDs!).
     - **Anti-Spoiler 2-Token Compositional XOR Modality Encoding**: Every candidate binding clause begins with a pair `(MOD_A, MOD_B)` drawn from `{POS, NEG} x {POS, NEG}` (with multiple token aliases per polarity so **NO single token ID and NO 1-token bag-of-words classifier** can distinguish valid `ASSERTION` `(POS, POS)/(NEG, NEG)` from non-binding `QUOTED/HYPOTHETICAL/REJECTED` `(POS, NEG)/(NEG, POS)`!).
     - **Counterfactual Fork** placed strictly **outside** the `local_window = 128` (e.g., lag `>= 256` tokens before query so Block 2's local attention CANNOT directly attend to the fork!):
       - `Control` world revises unrelated alias `NOVA -> REC_new`;
       - `Revision` world revises target alias `MIRA -> REC_new` (uniform over the other `P - 1` archive pages!).
       - Note: `lexical_distractor` clauses mentioning `REC_new` without valid binding to `MIRA` appear after the fork in BOTH worlds!
     - **Query Suffix**:
       - Target query (`[QUERY_OPEN, MIRA, REL, QUERY_CLOSE]`) predicting the 4 payload bytes (exact 32-bit match) + gold target page index `gold_target_page`;
       - Unrelated alias probe query (`[QUERY_OPEN, OTHER_ALIAS, REL, QUERY_CLOSE]`) measuring collateral preservation ($D_{\text{collateral}}$ and unaffected accuracy);
       - **Concurrent Local-Window Preservation Probe** (active in `regime="residual_contention"`, optional in `regime="standard_revision"`): a local tag `[LOCAL_TAG_OPEN, LOCAL_KEY, LOCAL_VAL]` written 32–64 tokens before the query (inside `local_window = 128`), queried at the **exact same final query position** to directly test GPT's §2.2 Conditional Residual-Interference Theorem ($\operatorname{Im}(P_Q) \subseteq W_Q(\ker C)$)!
  3. **Supported Phase-II Evaluation Slices**:
     - `single_alias_flip` (primary paired counterfactual suite, both `standard_revision` and `residual_contention` modes!)
     - `global_rule_compatible` (1 shared rule revision redirects multiple dependent entity queries!)
     - `global_rule_incompatible_perm` (rank-1 negative control!)
     - `quoted_hypothetical_rejected` (non-binding XOR modality clauses!)
     - `lexical_distractor`
     - `intra_chunk_double_flip` (`A -> B -> A` and `A -> B -> C` within chunk `C = 16`!)
     - `ood_aliases` (held-out token IDs `112..127`)

---

### 2.2 `remapkv/phase2_models.py` — Exact 2-Block Fair 6-Arm Architecture Matrix
Implement ALL 6 Stage-1 arms strictly obeying GPT Turn-2 §3.2's **exact 2-Block serial-stage fairness contract** (NO model receives any parsed `key_id`/`value_id`/`event_label` input — **raw token IDs `(B, L)` ONLY!**):

- **Shared 2-Block Backbone (`d_model = 128`, `n_heads = 4`, `d_h = 32`, `ffn_hidden = 256`, `local_window = 128`, `page_size = 16`, `chunk_size = 16`, shared `K = 1` remote archive page across all heads in Block 2!)**:
  - Shared `TokenEmbedding(V, d_model)` -> **Block 1** (`RMSNorm -> Mixer-1 -> Residual -> RMSNorm -> SwiGLU/GELU FFN-1 -> Residual`) -> **Block 2** (`RMSNorm -> Mixer-2 -> Residual -> RMSNorm -> SwiGLU/GELU FFN-2 -> Residual`) -> Final `RMSNorm` -> Output Heads (4-byte payload head `d_model -> 4 * 256`, plus local-probe head `d_model -> 64` when enabled).
  - **Shared Block-2 Archive Reader (`NoPESparseRemotePlusLocalAttention`)**:
    - Immutable archive pages (`0 .. P*B - 1`) produce **unrotated semantic keys `K_sem`** (per token), values `V`, and learned page address summaries `a_b` (`(B, P, d_model)` via lightweight page pooling over Block-1 archive hidden states — computed ONLY from prefix archive tokens so strictly identical across counterfactual Control/Revision worlds!).
    - **Single shared `K = 1` remote page selection across all heads** using unrotated semantic score `s_{t,b} = (q_tilde_remote @ a_b^T) / sqrt(d_model)` (same NoPE score space for routing and remote fine attention!).
    - Local sliding window (`W = 128`) uses standard causal **RoPE** attention over recent tokens `[t - W + 1 .. t]`, combined with remote fine NoPE attention output via learned per-head projection!
    - **Crucial**: Support **exact Phase-II counterfactual interventions** cleanly via module hooks / explicit `forward_with_intervention(...)`:
      - `swap_recurrent_state`: swap ONLY Block-1 final recurrent state between paired Control & Revision worlds while keeping post-fork contextual KV fixed;
      - `swap_post_fork_kv`: swap ONLY post-fork contextual KV (`t >= fork`) in local attention while keeping recurrent state & immutable archive fixed (directly controlling for `Compute, Commit, Retrieve` `2612.23920`!);
      - `swap_address_correction`: swap ONLY Block-1's side-channel `Delta_q` (in `A4`) or residual shift `Delta_x` (in `A3`) at the query position!

- **Exact Per-Arm Mixers (ALL initialized randomly from scratch — ZERO analytic init!)**:
  1. **`A0` (`nsa_only`)**: Block 1 = Local RoPE attention (`W=128`); Block 2 = Shared NoPE sparse remote (`K=1`) + local RoPE attention. (0 recurrent stages, 1 sparse stage.)
  2. **`A1` (`parallel_gdn_nsa`)**: Block 1 = Local RoPE attention (`W=128`); Block 2 = Real Gated DeltaNet running in **parallel** with NoPE sparse remote (`K=1`) + local RoPE attention, fused **additively at Block-2 output only** (no query modulation!).
  3. **`A2` (`lansa_gdn_nsa` — Primary Practical Competitor, `arXiv:2510.20787` style)**:
     - Block 1 = **Real Gated DeltaNet (`arXiv:2412.06464`)** (causal DepthwiseConv1D `k=4`, signed L2-norm keys, input-projected exponential decay gate `g_decay(x) in (0, 1)` + input-projected delta step `beta(x) in (0, 1)`, chunkwise upper-triangular WY recurrence!) writing to the shared residual stream;
     - Block 2 = Shared NoPE sparse remote (`K=1`) + local RoPE attention!
  4. **`A3` (`residual_remap` — Explicit Residual Query Control)**:
     - Block 1 = Editable single-state `(M, G)` per head (causal DepthwiseConv1D `k=4`, `signed_norm` keys/values, Full Gram Cholesky support `gram_support_cholesky` in FP32, `guarded_directional_innovation`, `deadzone_gate` with 2-layer MLP admission head, corrected upper-triangular WY Mode W chunk update + optional Mode S `C=1` eval!) writing `Delta_x = W_res(gamma * r)` **into the shared residual stream** before FFN-1 and Block 2!
     - Block 2 = Identical shared NoPE sparse remote (`K=1`) + local RoPE attention!
  5. **`A4` (`remapkv` — Stage-1 Primary Method)**:
     - Block 1 = **IDENTICAL editable `(M, G)` mixer, support estimator, admission MLP, and parameter count to `A3`** (Block 1 passes `x` through residual + FFN-1 WITHOUT injecting the remote address shift `Delta_q` into the shared residual stream, so local attention and residual features stay interference-free!), while sending **`Delta_q = gamma * P_Q(r)` via the dedicated query side-channel** directly into Block 2's NoPE remote router & remote fine attention (`q_tilde_remote = q_remote + Delta_q`, leaving Block 2's local RoPE query `q_local` untouched!);
     - Block 2 = Identical shared NoPE sparse remote (`K=1`) + local RoPE attention!
  6. **`A7` (`slot_resolver` — Equal-Capacity Learned Slot/Alias Table)**:
     - Block 1 = Differentiable slot memory `(K_slot, V_slot)` with `S_slots` slots chosen to **match exact persistent-state bytes** of `(M, G)` per head (i.e., `2 * S_slots * d_h == 2 * d_h^2 => S_slots = d_h`), using soft attention read and learned content-gated soft slot overwrite purely from raw token embeddings (ZERO parsed IDs!), writing into residual stream before Block 2!
     - Block 2 = Identical shared NoPE sparse remote (`K=1`) + local RoPE attention!
  - *(Also provide a `num_local_prefix_blocks: int = 0` parameter so the 4-block confirmation `L -> L -> Mixer1 -> Mixer2` is already wired cleanly without rewriting models later!)*

- **Strict Resource Profile Method (`model.resource_profile(seq_len, num_pages)`)**:
  - Returns exact: `trainable_params`, `persistent_state_floats_per_head`, `persistent_state_bytes_fp32`, `archive_metadata_bytes_per_page`, `bytes_read_per_decode_token`, `serial_recurrent_stages`, `serial_sparse_stages`.
  - Verify `A2`, `A3`, `A4`, `A7` have **matched `serial_recurrent_stages == 1`, `serial_sparse_stages == 1`**, and matched `trainable_params` within `±8%`!

---

### 2.3 `remapkv/phase2_experiment.py` — Fair Multi-Arm Trainer, Evaluator, Counterfactual Suite & Latency Profiler
Implement `/usr/bin/python3 -m remapkv.phase2_experiment` with:
- `--smoke` (fast end-to-end CUDA smoke across ALL 6 arms `A0, A1, A2, A3, A4, A7`, `< 2 min` total on RTX 4060!)
- `--pilot` (3-seed 4K real competitive comparison across ALL 6 arms `A0..A7` on both `standard_revision` and `residual_contention`, evaluating `>= 512`–`2048` paired episodes per seed, saving full JSON ledger + paired seed CIs + decode latency `ms/token`!)
- `--arms A0,A1,A2,A3,A4,A7`, `--regime {standard_revision,residual_contention}`, `--aux-supervision {route_only,route_plus_event}`:
  - **CRITICAL FAIRNESS RULE**: In default `route_only` mode, **EVERY arm `A0..A7` receives the EXACT SAME loss `L_task + lambda_r * L_route` (ZERO extra supervision for `A4`!)**. In optional `route_plus_event` mode, ALL recurrent arms (`A2, A3, A4, A7`) receive identical event-gate supervision on their write gates!
- **Mandatory Outputs Saved to JSON (`remapkv/runs/phase2_gate2/`)**:
  - Per-arm resource profile (`trainable_params`, state bytes, metadata bytes, bytes/token, serial stages);
  - Step-0 untrained baseline vs. trained accuracy (32-bit exact payload match, target-page accuracy, stale-page rate, paired both-correct, unrelated accuracy & degradation pp, local-probe accuracy under `residual_contention`);
  - Soft-page functional KL (`D_target`, `D_collateral`);
  - **Phase-II Counterfactual Interventions**: (1) `swap_recurrent_state`, (2) `swap_post_fork_kv` (controlling for prefill/contextual KV commitment!), (3) `swap_address_correction` (A3/A4);
  - Stress slices (`global_rule_compatible`, `global_rule_incompatible_perm`, `quoted_hypothetical_rejected`, `lexical_distractor`, `intra_chunk_double_flip`, `ood_aliases`);
  - **Real CUDA Decode Latency Benchmark** (`ms/token` and peak VRAM MB at `seq_len = 4096` with identical batch size & warmup via `torch.cuda.Event`!).
  - Explicit **Gate 2 evaluation** comparing `A4` against the **strongest eligible `A2 / A3 / A7` competitor** across paired training seeds (95% CI, Quality route vs. Efficiency route!).

---

### 2.4 `remapkv/tests/test_phase2.py` — Comprehensive Phase II Verification Tests
Include fast deterministic unit tests verifying:
1. `test_phase2_benchmark_no_single_token_modality_spoiler`: confirms NO single token ID or 1D linear bag-of-tokens classifier separates valid assertions from quoted/hypothetical/rejected clauses in the XOR modality scheme!
2. `test_phase2_archive_identical_across_worlds_and_fork_outside_window`: confirms exact archive equality across paired worlds, exact 16K archive scaling (`512` pages), and fork strictly outside `local_window`.
3. `test_all_6_arms_forward_backward_and_parity`: builds all 6 arms (`A0, A1, A2, A3, A4, A7`), verifies parameter parity (`A2/A3/A4/A7` within `±8%`), serial-stage parity (`1` recurrent + `1` sparse for `A2/A3/A4/A7`), finite gradients, and `A3` vs. `A4` exact state/module parity.
4. `test_all_6_arms_strict_causal_invariance`: perturbing future tokens `t > t0` produces ZERO change to routing logits and outputs at `t <= t0` across ALL 6 arms!
5. `test_phase2_counterfactual_interventions_distinct`: verifies `swap_recurrent_state`, `swap_post_fork_kv`, and `swap_address_correction` are non-vacuous and cleanly decoupled (swapping identical archive does nothing; swapping post-fork KV vs. recurrent state tests distinct paths!).
6. `test_phase2_identical_loss_fairness`: verifies `route_only` training uses identical loss terms across all 6 arms.

---

## 3. Verification Commands You MUST Run Before Finishing
1. Run FULL pytest suite (Batch 001 + new Batch 002 tests):
   `/usr/bin/python3 -m pytest remapkv/tests/ -v`
2. Run fast CUDA smoke across ALL 6 arms (both `standard_revision` and `residual_contention`!):
   `/usr/bin/python3 -m remapkv.phase2_experiment --smoke --regime standard_revision --device cuda`
   `/usr/bin/python3 -m remapkv.phase2_experiment --smoke --regime residual_contention --device cuda`
   *(Do NOT launch the full multi-seed 4K `--pilot` sweep yet — we will pass Tier-L `read-only` post-build forensic audit on Batch 002 code FIRST per our pre-experiment gate, then run the full 3-seed 4K/16K pilot!)*
3. Verify `git status -s` shows ZERO modifications to any frozen MEIS v1 files or Batch 001 core/test files!
4. Report exact pytest counts, resource parity table across `A0..A7`, smoke timing, peak VRAM, and early directional smoke signals in English.
