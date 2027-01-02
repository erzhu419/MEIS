# Codex Harness Prompt — Worker W1: Backbone, ATMS Kernel, and All 9 Regime S Arms

**Language Policy**: Write all code, comments, tests, and your final report strictly in **English**.

**Role**: Implement the complete MEIS v5 Week-1 Regime S model architecture package (`meis_v5/atms.py`, `meis_v5/backbone.py`, `meis_v5/arms.py`) and comprehensive unit/causality/replay tests (`tests/v5/test_backbone_and_causality.py`).

## File Whitelist (STRICT — DO NOT EDIT ANYTHING OUTSIDE THIS LIST)
- `meis_v5/atms.py` (create)
- `meis_v5/backbone.py` (create)
- `meis_v5/arms.py` (create)
- `tests/v5/test_backbone_and_causality.py` (create)

Do NOT touch `meis_v5/config.py`, `meis_v5/contracts.py`, `remapkv/`, `hegelkv/`, `paper*/`, `phase*/`, or `workflow/`.

## Exact Shared Contracts (Already Committed)
Import from `meis_v5.config` (`ModelConfig`, `ALL_ARMS`, `count_backbone_params`, `PAD_ID`, `QUERY_SEP_ID`, `REC_HDR_ID`, `REC_VAL_ID`, `ANS_ID`) and `meis_v5.contracts` (`ATMSGraphSpec`, `StructuredRecord`, `MemoryContext`, `BatchSample`, `ForwardOutput`).

## Detailed Implementation Requirements

### 1. `meis_v5/atms.py`
Implement exact host-side ATMS support closure matching our sibling `Assumption-Agent` reference:
- `compute_grounded_support(grounded_roots: set[str], proofs: dict[str, list[tuple[str, ...]]], revoked_nodes: set[str] | None = None) -> set[str]`:
  - Least fixed point forward-chaining over OR-of-AND clauses.
  - Revoked nodes are excluded from `grounded_roots` and cannot become active via any clause (mandatory host quarantine).
  - Circular self-support (`C = A OR (B AND C)` when `A` is revoked) MUST NOT stay active.
  - Empty premise tuple `()` is unconditionally grounded unless the node itself is revoked.
- `compute_impact_region(seeds: set[str], old_edges: set[tuple[str, str]], new_edges: set[tuple[str, str]]) -> set[str]`: Reachability over `old_edges | new_edges`.
- `evaluate_graph_eligibility(spec: ATMSGraphSpec) -> tuple[set[str], dict[str, bool]]`: Returns active grounded set and per-node eligibility dict.
- `compute_record_eligibility(records: tuple[StructuredRecord, ...], graph: ATMSGraphSpec | None) -> tuple[bool, ...]`: Computes exact boolean eligibility per record from `graph` (all `True` if `graph is None`).

### 2. `meis_v5/backbone.py`
- Exact decoder-only backbone matching Turn-1 spec:
  - Tied input/output token embeddings (`nn.Embedding(cfg.vocab_size, cfg.d_model)`), `bias=False`, `pre_RMSNorm(eps=cfg.norm_eps)`, `SwiGLU` MLP (`gate`, `up`, `down`, `d_ff=1408`), RoPE (`rope_theta=10000.0`).
  - **EXACT param count invariant**: For `ModelConfig()`, `count_backbone_params(cfg) == 59_785_728`, and instantiating `SharedBackbone(cfg)` MUST have **exact `59,785,728` unique parameters** (verify in tests!).
- Three memory-safe attention modes (ZERO `T x T` full-mask allocations when running local/chunked at `T=4096..32768`!):
  1. `full_causal`: Standard causal `F.scaled_dot_product_attention(..., is_causal=True)` (with document-reset masking ONLY when multiple documents appear in a sequence, implemented efficiently via block/chunk or per-doc slice loops so `T=4096` stays well under `10.8 GiB`).
  2. `chunk_local`: Reshapes `[B, T, d]` -> `[B * n_chunks, chunk_size, d]` (padding tail cleanly to multiple of `chunk_size`) with document-local positions `[0..chunk_size-1]`, causal mask inside each chunk, and document-reset masking if a doc boundary falls inside a chunk! Must also provide `encode_spans_from_raw_ids(span_token_ids: Tensor) -> Tensor` for **Gate G1 physical raw-ID replay equivalence** (deterministic, zero cross-chunk dependency).
  3. `tiled_swa`: Processes query tiles of size `q_tile=chunk_size` (64) attending strictly to `[max(0, start - W) : end]` (`<= W + chunk_size = 320` KV tokens) with exact causal + `doc_id` reset mask (`[q_tile, kv_len]` tiny mask, NEVER `[T, T]`). Optional `torch.utils.checkpoint.checkpoint` per upper layer when `cfg.grad_checkpoint_upper=True`.
- Also support `isolate_query_segment=True` + `query_start_idx`: upper layers mask all keys at positions `< query_start_idx` for queries at `>= query_start_idx`, guaranteeing zero SWA relay of historical payloads on clean structured diagnostic queries!

### 3. `meis_v5/arms.py`
Implement `build_model(arm: str, cfg: ModelConfig) -> nn.Module` supporting ALL 9 arms in `ALL_ARMS`:
1. `full_causal`: 16 full-causal layers.
2. `swa_256`: 16 `tiled_swa(W=256)` layers.
3. `local4_swa12`: `encoder_layers` (4) `chunk_local(B=64)` + `upper_layers` (12) `tiled_swa(W=256)`.
4. `c3_loglinear`: `local4_swa12` backbone augmented with an **ordered chunk-level affine Fenwick/dyadic associative scan** (`F_2 o F_1 = (A_2 A_1, A_2 B_1 + B_2)`) using state dim `cfg.c3_state_dim` and `cfg.c3_num_levels` (explicitly exact associative composition — NO bogus rank-1 erasure claim!). Implement both `c3_scan_parallel` and `c3_scan_sequential_ref` to verify exact mathematical parity in tests. Compute and return exact physical `state_bits` in `ForwardOutput.state_bits` (for `chi = N * log2(A) / B_state` sweeps). When `sample.memory` is provided, C3 processes the linearized record stream strictly through its ordered state (NO privileged raw cross-attention!).
5. Shared memory-reader helper used cleanly by `c1_sparse`, `c1_diff`, `c2_fixed`, `direct_ptr`, and `c4_rtr`:
   - `Enc_addr`: Encodes `record.header_token_ids` via shared token embedding + lightweight mean-pool + projection (`d_model -> address_dim`), **strictly payload-blind** (NEVER reads `record.payload_token_ids`!).
   - `Enc_value`: Encodes `record.payload_token_ids` deterministically from raw token IDs using the replayable lower encoder (`chunk_local`), returning canonicalized span vectors (`[S, d_model]`, dropping physical page IDs and replacing with `canonical_role` embedding!).
   - **Query Representation**: Taken from the hidden state at the query segment (for structured queries, pooled/last query token BEFORE `<ans>` or causally at every query token position `>= query_start_idx`).
   - **Verified hard quarantine vs learned relevance**:
     - `eligible` boolean vector `g_i` from `memory.eligible_mask` (fallback `compute_record_eligibility(memory.records, memory.graph)`).
     - Auxiliary validity head predicts logits `z_valid` (`[R]`) strictly from `Enc_addr` header features + query (returns `valid_logits` & `valid_targets` = `g_i.float()` for `BCEWithLogitsLoss`).
     - In attention logits, apply `s_i' = s_i + log(sigmoid(z_valid[i]) + 1e-6)` when `g_i == 1`, and **`-inf`** when `g_i == 0` (when `ablation != "no_quarantine"`). Handle the all-quarantined edge case cleanly without NaNs (return zero value contribution / safe fallback vector so `no_valid_proof` abstains cleanly!).
   - **Canonical Isolated Value Cross-Attention Reader** (inserted after `cross_attention_after_layer`, i.e., layer 12): adds one residual cross-attention block (`d_model` MHA, `1,048,576` params) over the selected authorized canonicalized value spans, **strictly masking earlier history when `memory.isolate_query_segment=True`**.
   - **All 5 Memory-Reader Arms**:
     - `c1_sparse`: Standard positive softmax scoped sparse reader (inspects up to `B1+B2=16` eligible headers; reads selected `terminal_payload_budget` value spans via positive cross-attention).
     - `c1_diff`: **Scope-Differential** cross-attention applying the **exact same verified quarantine mask to BOTH positive and negative softmax branches** (`alpha = softmax(q1 K1^T/sqrt(d) + mask) - lambda * softmax(q2 K2^T/sqrt(d) + mask)`). Guarantees `d(out)/d(v_j) == 0` for every quarantined record `j`! Computes and returns `distractor_sensitivity = sum_{i in D} |a_i - lambda * b_i|` and `diff_lambda`.
     - `direct_ptr`: Equal-budget **1-pass hard pointer** (`16` headers inspected simultaneously in 1 shot, identical ATMS closure, identical auxiliary supervision, matched parameter allowance via small equal-width projection, identical payload read budget).
     - `c2_fixed`: **Fixed-shortlist 2-pass reranker**: Pass 1 selects top-`16` headers (`S_0`), Pass 2 refines/reranks **strictly inside `S_0`** (`S_1 ⊆ S_0` — cannot address records outside `S_0`!).
     - **`c4_rtr` (Flagship — Hegel Resolve-Then-Read)**:
       - **Pass 1 (Binding Resolution)**: Looks up up to `binding_header_budget` (`8`) binding headers using `q1 = W_q1 q`; computes `p1(b)` with verified eligibility mask + learned validity bias.
       - **Pass 2 (Fresh Conditional Address)**: Forms **brand-new conditional address** `q2 = W_q2 q + W_b e_{b_hat}` (where `e_{b_hat}` is the selected binding's payload-blind `Enc_addr` vector, or zeroed if `ablation == "no_binding"`!), and queries up to `terminal_header_budget` (`8`) **terminal headers ALLOWED OUTSIDE the Pass-1 shortlist** (total `8 + 8 = 16` header inspections matching `direct_ptr` and `c2_fixed`!).
       - **Training loss**: Exact path marginalization over all valid `(b, j)` pairs in `memory.valid_paths`: `route_loss = -log sum_{(b,j) in P*} p1(b) * p2(j | b)` (numerically stable `logsumexp`, differentiable into both `W_q1/W_q2/W_b` and `Enc_addr`!). For `direct_ptr` / `c1_*`, compute `-log sum_{j in valid_terminals} p(j)`. For `c2_fixed`, compute path loss restricted to records inside `S_0`.
       - **Hard payload read** (strictly `k = payload_budget`, default `1`, or `2` when requested; or all `16` when `ablation == "force_k16"`): passes ONLY canonicalized authorized value spans (`Enc_value`) to the isolated cross-attention reader!
       - **Inference ablation kwarg `ablation: str | None = None`**: support `"no_binding"`, `"lww"` (latest-write-wins ignoring ATMS proof closure), `"no_quarantine"`, `"shuffle_proofs"`, `"force_k16"`, `"oracle_route"`, and `payload_budget: int | None = None`.
   - Also expose `model.forward_sample(sample: BatchSample, ablation=None, payload_budget=None, force_expansion=False, replay_raw_ids=False) -> ForwardOutput` and `model.count_params() -> dict[str, int]`.

### 4. `tests/v5/test_backbone_and_causality.py`
Write rigorous pytest tests (zero warnings under `pytest -W error`):
1. `test_backbone_param_count_exact`: `count_backbone_params(ModelConfig()) == 59_785_728` AND real `SharedBackbone(ModelConfig())` unique params `== 59_785_728`.
2. `test_atms_grounded_closure_and_circular_support`: `A->B->C`, `C=(A&B)|(D&E)` survival/revocation/restoration, circular `C=A|(B&C)` non-self-justification, union impact region with deleted edges.
3. `test_gate_g0_causality_and_doc_reset`: Future-token perturbation gives exact `0.0` diff on earlier logits across `full_causal`, `swa_256`, `local4_swa12`, `c3_loglinear`. Cross-document leakage is `0.0`.
4. `test_gate_g0_c4_counterfactual_invariance`: Swapping EVERY non-selected / competing / rejected payload on `c4_rtr` (with `isolate_query_segment=True` and identical resolved record) produces exact `0.0` logit diff!
5. `test_gate_g0_c1_diff_quarantine_zero_grad`: Quarantined record `j` has exact `0.0` gradient `d(loss)/d(v_j)` on `c1_diff`!
6. `test_gate_g1_physical_replay_equivalence`: Gathered chunk-local representations vs `encode_spans_from_raw_ids()` physical replay match `< 1e-5` (FP32) on `local4_swa12` and `c4_rtr`.
7. `test_c3_loglinear_scan_vs_sequential_parity`: Parallel associative scan matches sequential reference `< 1e-5` (FP32) and handles non-commutative updates accurately; reports positive `state_bits`.
8. `test_all_9_arms_forward_backward_tiny`: Every arm in `ALL_ARMS` runs forward + backward on `ModelConfig.tiny()` with finite non-zero gradients and no NaNs/Infs.
9. `test_all_c4_ablations_and_all_quarantined_safe`: All 6 ablations + `payload_budget=2` + all-quarantined context run cleanly without NaN/crash.

## Verification Command
Run locally (or verify syntax + tiny CPU pytest):
`python3 -m pytest -W error -v tests/v5/test_backbone_and_causality.py`
Report exact files created, param census of all 9 arms (on full `ModelConfig()`), and exact pytest summary.
