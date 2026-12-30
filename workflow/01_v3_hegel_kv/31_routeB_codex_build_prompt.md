# Route-B Codex Build Harness: `KVBindHier-NL` + `Qwen2.5-3B-Instruct` Reader Ceiling Check

**Language requirement**: Write ALL code, docstrings, comments, tests, and your final summary strictly in **English**.

## Mission & Context
We are executing **Route B** in the `MEIS` repository (`/home/erzhu419/mine_code/MEIS`, branch `meis-v3-hegel-kv`).
Turn-5 open-domain experiments on `Qwen2.5-1.5B-Instruct` (`LongMemEval-KU` 8K/16K and `NoLiMa` 4K/16K) showed:
1. A hand-written zero-training lexical `I_replace` gate had `0/45` positive activations on 16K `LongMemEval-KU`, leaving `A == S` and `RD == RC`.
2. Even the equal-budget `K=16` `Oold` oracle only gave `+1/78` hits (`65.38%` vs `64.10%`) on 16K `Qwen2.5-1.5B-Instruct` (while `Oold` gave `+5/75` at 8K, and `Onear`/`Orand` raised 16K F1 from `0.248` to `0.280`/`0.298`).
3. On `R6-Retained 16K`, `b1_symtree` already matched `oracle_page` identically at `32.81%` paired (`57.03%` mean) on Ampere (`jtl110gpu`).

Route B therefore builds two clean, standalone modules:
- **Candidate B (`KVBindHier-NL`)**: A pure-synthetic, 100% leak-free English multi-session belief-revision router trained exclusively on procedural natural-language update/hard-negative/non-update episodes using a 2-shell causal delta-WY associative memory (`mode_w_chunk_wy` from `hegelkv/r6_kvbind_hier.py`), a neural conflict/overwrite scorer, a 4-way query-role head, and normalized `b1_symtree`-style directory & SnapKV modulation with exact zero-collateral no-op (`max(stale_prob) < act_thresh`).
- **`Qwen2.5-3B-Instruct` Reader Ceiling Check**: A standalone diagnostic evaluating whether a 3B reader (`num_hidden_layers=36, hidden_size=2048, num_attention_heads=16, num_key_value_heads=2`) clears the 1.5B 16K ceiling on `LongMemEval-KU` (8K/16K) and `R6-Retained`/`R6-Evicted` (16K), staying `<= 10.2 GB` VRAM on 11 GB SM75 RTX 2080 Ti (`node007`).

## STRICT FILE WHITELIST (Create ONLY these 5 NEW files!)
1. `hegelkv/sota_bench/synth_nl_gen.py`
2. `hegelkv/sota_bench/kvbind_nl.py`
3. `hegelkv/sota_bench/train_eval_kvbind_nl.py`
4. `hegelkv/sota_bench/diag_qwen3b_ceiling.py`
5. `hegelkv/tests/test_kvbind_nl.py`

## STRICT FROZEN BOUNDARIES (ZERO edits!)
Do NOT modify ANY existing file in the repository, especially:
- `remapkv/`, `hegelkv/interface.py`, `hegelkv/__init__.py`, `hegelkv/modules/`
- `hegelkv/r6_qwen_adapter.py` (contains verified efficiency fixes; read only for reference)
- `hegelkv/r6_kvbind_hier.py` (import `mode_w_chunk_wy` and `signed_norm` directly; do NOT edit)
- ALL existing files in `hegelkv/sota_bench/` (`datasets.py`, `metrics.py`, `run_sota_eval.py`, `sparse_qwen.py`, `open_domain_policy.py`, `replay_engine.py`, `run_t5_matrix.py`, `aggregate_t5_matrix.py`, `run_node_env.sh`)
- ALL existing test files (`test_sota_bench.py`, `test_t5_open_domain.py`, etc.)

## STRICT HARDWARE & RUNTIME RULES
- **DO NOT run CUDA/GPU commands, `pytest` on GPU, or large model downloads locally.** Local CPU syntax/import checks (`python3 -m py_compile ...`) and lightweight pure-CPU tiny-shape unit tests (`pytest hegelkv/tests/test_kvbind_nl.py` with CPU-only tiny configs, `< 15s`) are fine if needed, OR skip GPU tests and let Neon run CUDA pytest remotely on `jtl311linux` `CUDA_VISIBLE_DEVICES=1`.
- **Mandatory MEIS-v3 Efficiency Rules (ALL new files MUST obey)**:
  1. **Default `--no-grad-checkpoint` (`grad_checkpoint: bool = False`)** everywhere in `kvbind_nl.py` and `train_eval_kvbind_nl.py`.
  2. **Truncate unused trailing decoder layers** (`del model.layers[max_layer + 1:]` before `.to(device)`!) whenever loading a Qwen2 backbone strictly for hidden-state feature extraction (e.g., `del model.layers[21:]` when extracting `L12` and `L20` features on `Qwen2.5-1.5B-Instruct`, saving ~1.0–1.5 GB dead VRAM). Verify equivalence in tests!
  3. **Row-by-row `batch=1` encoding** whenever encoding long frozen prefixes (`seq_len > 4096` or `batch > 1`) to avoid quadratic/doubled temporary inference activations.

---

## Detailed Specification for Each of the 5 Files

### 1. `hegelkv/sota_bench/synth_nl_gen.py`
A deterministic, **100% leak-free** procedural English multi-session belief-revision dataset generator.

**Anti-Leakage Mandate**:
- ZERO text, answers, question IDs, entity names, or verbatim templates copied from `LongMemEval` or `NoLiMa`.
- Strictly **disjoint** domain/topic/slot pools across `train`, `val`, and `test` splits! E.g.:
  - `train`: 8 everyday domains (e.g., home appliances, garden beds, transit passes, study schedules, hobby clubs, kitchen inventory, workout routines, pantry subscriptions).
  - `val`: 4 completely disjoint domains (e.g., workshop tools, music practice, aquarium setup, neighborhood errands).
  - `test`: 4 completely disjoint domains (e.g., campsite gear, photography kit, board-game league, cycling maintenance).
- Every domain has multiple distinct attributes/slots, natural paraphrased templates for initial state, updates (0, 1, 2, or 3 updates across sessions), reaffirmations, different-attribute mentions, lookalike distractors (same value type or similar entity prefix), and irrelevant chatter sessions (so non-update episodes exist naturally).
- **Exact LongMemEval ChatML rendering compatibility** (matching `datasets.py` `_HISTORY_CHAT`, `_session`, and `_pack_history` conventions — **NO magic synthetic keywords** like `[UPDATE]`, `Vault`, or `Project X`):
  - Prefix starts with `_HISTORY_CHAT` style system/user header:
    `"<|im_start|>system\nYou are a helpful assistant with long-term memory. Answer concisely using ONLY the most up-to-date information.<|im_end|>\n<|im_start|>user\nConversation History:\n\n"`
  - Sessions formatted as `"[Session YYYY/MM/DD (Day) HH:MM]\nUser: ...\nAssistant: ...\n\n"`
  - Question formatted as `"\nQuestion (as of YYYY/MM/DD (Day) HH:MM): ...\nProvide only the concise, most up-to-date answer.<|im_end|>\n<|im_start|>assistant\n"`
  - Chronological timestamps that advance monotonically across sessions (matching real multi-session ordering).
- **Balanced 4-role + no-update mix WITHOUT magic role-leaking cues**:
  Target episode distribution:
  - `50%` `current` (asks for the latest active value after 1–3 updates, using diverse natural English phrasings, including implicit ones without the word "currently"!)
  - `15%` `previous` (asks for the immediately preceding distinct value before the latest update, when `>= 1` update occurred)
  - `10%` `initial` (asks for the very first value recorded before any updates, when `>= 1` update occurred)
  - `15%` `compare` (asks to contrast or list both initial/previous and latest values)
  - `10%` `non_update` (asks about a fact that was either NEVER updated or only reaffirmed, plus distractors; gold target is zero suppression / keep active fact!)
- **Hard Negative Types** included in every split:
  - `reaffirm`: restating the same value without changing it (must NOT trigger overwrite/stale suppression!).
  - `diff_attr`: updating a different attribute of the same topic/domain (must NOT overwrite the queried slot!).
  - `lookalike`: another entity/item sharing similar wording/value format.
  - `non_update`: 0-update episode where `stale_mask` is all False (tests exact zero-collateral no-op!).
- **Data structures & API**:
  - `@dataclass(frozen=True) class SynthNLEpisode`:
    - `episode_id: str`
    - `split: str` (`"train" | "val" | "test"`)
    - `domain: str`
    - `role: str` (`"current" | "previous" | "initial" | "compare" | "non_update"`)
    - `role_id: int` (`0=current, 1=previous, 2=initial, 3=compare`; `non_update` uses `0=current` with `is_update=False` and `stale_unit_mask` all False, or documented cleanly — keep a 4-way `role_id in {0,1,2,3}` plus `is_update: bool`!)
    - `n_updates: int` (`0..3`)
    - `hard_neg_types: tuple[str, ...]`
    - `prefix_ids: list[int]`
    - `question_ids: list[int]`
    - `unit_spans: list[tuple[int, int]]` (half-open token spans aligned cleanly with `parse_public_units` or per-sentence assertion spans inside the rendered prefix; let's support using `open_domain_policy.parse_public_units` directly or sentence spans matching it!)
    - `unit_session_idx: list[int]`
    - `unit_can_write: list[bool]`
    - `unit_page_weights: list[dict[int, float]]`
    - `latest_unit_idx: int` (index into `unit_spans` of the latest evidence unit, or `-1` if none)
    - `prev_unit_idx: int` (`-1` if `< 1` update or `< 2` distinct values)
    - `init_unit_idx: int` (`-1` if `0` updates)
    - `stale_unit_mask: list[bool]` (True ONLY for superseded earlier units of the queried slot when `role == "current"` and `n_updates >= 1`; all False for `non_update` and `reaffirm` and `diff_attr` and `compare`! Also expose `superseded_unit_indices: list[int]` independent of query role so the conflict/overwrite head trains cleanly across all roles!)
    - `latest_pages: list[int]`, `stale_pages: list[int]`, `init_pages: list[int]`, `prev_pages: list[int]`
    - `target_value: str`, `stale_values: list[str]`
  - `generate_synth_episodes(tokenizer, split: str, n_episodes: int, *, seed: int = 1, page_size: int = 64, local_window: int = 512, min_sessions: int = 6, max_sessions: int = 14, max_seq_len: int = 4096) -> list[SynthNLEpisode]`
  - Ensure `assert_disjoint_splits()` helper validates zero domain/template/value overlap across `train`, `val`, `test`, and zero accidental overlap with a small sentinel check.
  - Ensure **unit index invariance**: shuffling distractors/non-evidence text does not corrupt labels; span indices map strictly to the rendered `prefix_ids`.
  - Keep lengths reasonable for fast caching (e.g., `600–2500` tokens typical, configurable `min_sessions`/`max_sessions`/`max_seq_len`), while supporting longer distractor padding (up to 16K) for optional length-generalization eval.
  - IMPORTANT: Parse units via `open_domain_policy.parse_public_units(tokenizer, prefix_ids, page_size, n_remote, eligible_page_ids)` so that training units and zero-shot `LongMemEval-KU` / `NoLiMa` evaluation units use the **EXACT SAME** unit segmentation code! Map each gold evidence character span (known during generation) to the overlapping `PublicUnit` indices.

### 2. `hegelkv/sota_bench/kvbind_nl.py`
The neural hierarchical belief-revision router + efficiency-compliant truncated Qwen2 feature extractor.

**Efficiency-Compliant Feature Extractor**:
- `load_truncated_qwen_backbone(model_path: str | Path, device: torch.device, *, max_layer: int = 20, dtype: torch.dtype | None = None)`:
  - Loads `Qwen2Model.from_pretrained(path, local_files_only=True, dtype=dtype, attn_implementation="sdpa")`.
  - Checks `len(model.layers) > max_layer`.
  - **Executes `del model.layers[max_layer + 1:]` BEFORE `.to(device)`** (saves ~1.0–1.5 GB dead VRAM on 1.5B, and proportionally more on 3B!).
  - Sets `.requires_grad_(False).eval()`.
- `extract_l12_l20_features(backbone, input_ids: Tensor, unit_spans: Sequence[tuple[int, int]] | None = None, *, layers: tuple[int, int] = (12, 20), pool_last_k: int = 8) -> dict[str, Tensor]`:
  - **Always encodes row-by-row (`batch=1`)** whenever `input_ids.size(0) > 1` and `input_ids.size(1) > 4096` (or always loops over batch rows when `seq_len > 4096` to cap peak activations!).
  - Uses SM75-safe chunked causal attention automatically when `backbone` runs on pre-Ampere GPUs (`compute capability < 8`) and `seq_len > 512` (wait: check how `transformers` SDPA behaves on SM75 or reuse `_causal_prefill` logic from `sparse_qwen.py` inside a clean helper without modifying `sparse_qwen.py`! That guarantees zero 12 GB OOM on RTX 2080 Ti `node007` even for 16K prefixes!).
  - Captures hidden states right after decoder block `layers[0]` (`12`) and `layers[1]` (`20`) and stops immediately via an `_EarlyExit` exception (just like `r6_qwen_adapter.py`).
  - Pools each unit span `[lo, hi)` using the last `pool_last_k=8` tokens + `LayerNorm` + L2 normalize (`_normalize_summary`), matching `sparse_qwen.py:_pool_units`! Returns `unit_l12`, `unit_l20`, `unit_valid` (all FP32 `[U, H]`).
  - Also supports extracting query features `q_l12`, `q_l20` (last-8-token pool over question span `[q_lo, q_hi)`).
  - For tiny synthetic unit-test backbones with `num_hidden_layers >= 21`, verify `load_truncated_qwen_backbone` produces bit-identical `L12` and `L20` outputs compared to the full untruncated `Qwen2Model`!

**Core Neural Architecture (`KVBindNLRouter(nn.Module)`)**:
Supports 3 clean, directly comparable variants via `variant: str`:
- `"wy_hier"` (FULL Candidate B):
  1. **Dual-layer projection**: concatenates normalized `(unit_l12, unit_l20)` -> RMS-normed per stream -> learned linear projections into `d_state` (default `64`) for key (`k_t`), value (`v_t`), write gate (`alpha_live`, `alpha_init`), and slot/conflict descriptor (`c_t`).
  2. **2-shell causal delta-WY associative memory**: directly imports and calls **`mode_w_chunk_wy`** and **`signed_norm`** from `hegelkv.r6_kvbind_hier`!
     - Writes sequentially over writable units (`can_write=True`) in chunks (`chunk_size=32`, causal order!) producing two orthogonal shells:
       - `M_live`: updated when a new assertion writes/overwrites a slot (delta-WY naturally overwrites prior values sharing the same bound key direction!).
       - `M_init`: high-resistance initial anchor shell (suppressed on subsequent overwrites so it preserves initial beliefs!).
       - Also tracks `M_prev` (or delayed snapshot / gated lag read from the delta-WY update residual `V - M_prev_step @ K`!) so `previous` queries can retrieve the superseded value cleanly!
     - **Default `grad_checkpoint: bool = False`** (honoring MEIS-v3 Rule 1!).
  3. **Neural conflict / overwrite scorer** (replaces brittle hand-written lexical `I_replace`!):
     - For each writable unit `t`, computes the causal delta-WY **innovation/conflict residual** against `M_live_{t-1}` at key `k_t`:
       `pred_v_t = M_live_{t-1} @ k_t`, `conflict_vec_t = [k_t, v_t, pred_v_t, v_t - pred_v_t, <v_t, pred_v_t>, ||pred_v_t||]`, plus query-blind learned overwrite logit `overwrite_logit_t = MLP(conflict_vec_t, unit_feat_t)`.
     - **Crucial causal invariance**: modifying or permuting any future unit `> t` or any metadata/annotation MUST NOT change unit `t`'s write gate, `M_live_t`, `M_init_t`, or `overwrite_logit_t`.
     - For each pair `(earlier u < t, later t)` among causal writable units (masked strictly to `u < t` and `can_write[u] & can_write[t]`!), predicts pairwise supersession score `supersede_prob[u, t] = sigmoid(MLP([k_u·k_t, v_u·v_t, pos_gap, overwrite_logit_t, conflict_norm_t, u_feat_proj, t_feat_proj]))`.
     - Crucially, `stale_prob[u]` given query `q` combines:
       - query-relevance to the slot (`rel_q[t]`, `rel_q[u]`) from both `L12`/`L20` and `M_live`/`M_init` readouts,
       - `supersede_prob[u, t]` (did a later unit actually overwrite `u`? Zero for `reaffirm`, `diff_attr`, `non_update`!),
       - **4-way query-role head** (`role_logits = RoleMLP(q_feat, m_live_q, m_init_q)` over `[current, previous, initial, compare]`):
         - For `current` (`role_prob[0]`): stale score targets superseded earlier units (`u` overwritten by a later `t`).
         - For `previous`/`initial`/`compare`: role guard **protects** historical/initial units from suppression (multiplies stale suppression gate down toward 0 via learned/structured role guard `guard_current = role_prob[0] * (1 - max(role_prob[1], role_prob[2], role_prob[3]))` or differentiable `role_prob[0]`)!
  4. **Normalized `b1_symtree` directory & SnapKV modulation with EXACT zero-collateral no-op**:
     - Computes per-page `stale_prob_page[p]` (aggregating `stale_prob[u]` weighted by `unit.page_weights[p]`) and `boost_prob_page[p]` (from `M_live`/`M_init`/`M_prev` readouts conditioned on predicted role `role_prob`, normalized cleanly across pages).
     - **Hard No-Op Gate**: if `max_p(stale_prob_page[p]) < act_thresh` (default `0.5`, tuned strictly on synthetic `val`!), returns **exact zero modulation**: `delta_scores = zeros_like(...)`, `excluded_pages = frozenset()`, `activated = False`, `noop = True` — guaranteeing **100% bit-identical** SnapKV slates when inactive!
     - When active, exposes:
       - `B_Snap`: stale-suppression log-prior penalty `-beta_stale * stale_prob_page[p]` on SnapKV page scores (no forced eviction unless `hard_evict=True`).
       - `B_Snap_R`: stale suppression + role-conditioned evidence boost `+beta_boost * boost_prob_page[p] - beta_stale * stale_prob_page[p]`.
       - `B_Tree`: normalized `b1_symtree`-style hierarchical page reranking / directory score combining level-pooled page scores (`fanout=4` symmetric tree) with `B_Snap_R` modulation under exact fixed budget `K`.
- `"pairwise"` (Ablation 1 — **no WY memory**):
  - Same projection dim, same conflict MLP capacity, same 4-way role head, same page modulator, **WITHOUT** `mode_w_chunk_wy` associative memory (`M_live`, `M_init`, `M_prev` are disabled / replaced by zero or independent MLP unit embeddings with pairwise `(u, t)` cosine + MLP scoring only). Clean causal test of whether delta-WY adds real value!
- `"wy_current_only"` (Ablation 2 — **no `M_init` / `M_prev` / role guard**):
  - Uses `M_live` delta-WY memory, **WITHOUT** `M_init` shell, `M_prev` readout, or 4-way role guard (always behaves as `current` suppression when `max(stale_prob_page) >= act_thresh`). Clean causal test of whether multi-shell + role protection prevents historical/comparison regressions!

Also provide a clean `compute_kvbind_nl_loss(outputs, batch_targets, *, weights=...)` implementing multi-task training loss:
- `loss_stale`: BCE on per-unit `stale_logits` (heavy false-positive awareness so `non_update`/`reaffirm`/`diff_attr` stay below `act_thresh`!).
- `loss_overwrite`: BCE on per-unit causal `overwrite_logits` against `is_overwrite_unit`.
- `loss_supersede`: BCE on `(u, t)` upper-triangular `supersede_logits` (`u < t`).
- `loss_role`: 4-way CE on `role_logits`.
- `loss_page_latest` / `loss_page_target`: CE / ranking loss on page boost logits targeting the role-appropriate evidence pages (`latest_pages` for `current`, `prev_pages` for `previous`, `init_pages` for `initial`, both for `compare`).
- `loss_noop`: explicit margin penalty `relu(max_stale_prob - (act_thresh - 0.1))` on `non_update` / `reaffirm`-only episodes!

### 3. `hegelkv/sota_bench/train_eval_kvbind_nl.py`
End-to-end CLI supporting 3 clean modes:
1. `--mode cache-features`:
   - Generates `train` (default `4096`), `val` (default `512`), and optional `test` (default `512`) pure-synthetic `KVBindHier-NL` episodes using `synth_nl_gen.py`.
   - Verifies `assert_disjoint_splits()` before caching!
   - Loads `Qwen2.5-1.5B-Instruct` via `load_truncated_qwen_backbone(..., max_layer=20)` (**deletes layers 21..27 BEFORE `.to(device)`**!).
   - Extracts FP32 `(unit_l12, unit_l20, q_l12, q_l20)` row-by-row (`batch=1` for `>4096`, BF16 backbone compute, FP32 pooled cache) and saves compact `.pt` shard(s) under `--cache-dir` (record `commit_sha`, `model_path`, `n_train`, `n_val`, `seed`, `peak_vram_mb`, `wall_sec`).
   - Supports `--max-episodes` for fast testing and `--model-path tiny` for CPU smoke tests.
   - Emits `SCHEDULEURM_PROGRESS` JSON lines periodically so `scheduler` tracks ETA cleanly!
2. `--mode train`:
   - Loads cached features from `--cache-dir` (zero LLM load during router training — ultra fast!).
   - Trains `KVBindNLRouter(variant=args.variant, grad_checkpoint=args.grad_checkpoint)` with **`--no-grad-checkpoint` as default**!
   - AdamW + warmup + cosine decay, gradient clipping, configurable `--epochs` (default `15`), `--batch-size` (default `32` episodes padded cleanly per batch with masks), `--lr` (default `3e-4`), `--seed`.
   - Evaluates **strictly on synthetic `val`** after every epoch, computing:
     - `val_role_acc`, `val_stale_auroc`, `val_stale_f1`, `val_stale_fp_rate` (on `non_update` + `reaffirm` + `diff_attr`), `val_noop_exact_rate` (fraction of `non_update` episodes with `max(stale_prob) < act_thresh`), `val_page_latest_recall_at_k`, `val_page_role_recall_at_k`, and composite `val_selection_score` (rewarding high stale F1 + role acc + page recall while penalizing `val_stale_fp_rate` on non-updates!).
   - Tunes `act_thresh` **strictly on synthetic `val`** (grid over `[0.3, 0.4, 0.5, 0.6, 0.7, 0.8]` maximizing stale F1 subject to `non_update_fp_rate <= 0.05`, falling back cleanly if none meets 5% and recording exact FP rate!).
   - Saves best checkpoint (`ckpt_best.pt`) and full `summary.json` (plus `val_history.json`) under `--output-dir`.
   - **Zero LongMemEval or NoLiMa files are ever touched in `cache-features` or `train`!**
3. `--mode eval-zeroshot`:
   - Loads frozen checkpoint (`ckpt_best.pt` with its val-selected `act_thresh` — NO tuning on test!).
   - Loads `Qwen2.5-1.5B-Instruct` via `SparseQwenEngine` (full 28 layers, BF16, SM75-safe chunking).
   - Evaluates `LongMemEval-KU` (`8K`/`16K`, `prompt_mode="chat"`, `page_size=64, local_window=512, sink_pages=1, top_k=16, obs_window=32`) and/or `NoLiMa` (`4K`/`16K`, `n=100`, `prompt_mode="chat"`, `seed=1`).
   - Arms: `S` (stock SnapKV), `B_Snap`, `B_Snap_R`, `B_Tree`, `Oold`, `Orole_replay_k16` (all sharing ONE immutable `prefix_digest`-verified KV cache per item!).
   - Note: `B_Snap`/`B_Snap_R`/`B_Tree` MUST only receive `PublicDocInput` (rendered tokens, `parse_public_units`, `unit_l12`, `unit_l20`, `q_l12`, `q_l20`) — **ZERO** evidence spans, `latest_evidence_pages`, `earlier_evidence_pages`, or evaluator gold answers! Verify no-op identity (`changed_slates == 0`, exact token match vs `S`) whenever `max(stale_prob_page) < act_thresh`.
   - Outputs per-item JSONL + `summary.json` with paired `Fix/Loss/Net`, `SubNum`, `Substr`, `F1`, `TokenRecall`, `activated`, `noop`, `changed_slate_vs_S_frac`, `role_counts`, `peak_vram_mb`, `wall_sec`, and `SCHEDULEURM_PROGRESS` ticks.
   - Note for `Orole_replay_k16`: evaluator-only ceiling arm using gold role (`current`: evict earlier evidence pages, `previous`/`initial`: exclude latest only if `>=1` earlier, `compare`: keep union-anchored K=16). Mark explicitly as `evaluator_oracle=True`.

### 4. `hegelkv/sota_bench/diag_qwen3b_ceiling.py`
Standalone `Qwen2.5-3B-Instruct` reader ceiling diagnostic (must run cleanly in `<= 10.2 GB` VRAM on 11 GB SM75 RTX 2080 Ti `node007`!).

**Critical 3B Model Note**:
- `Qwen2.5-3B-Instruct` has `num_hidden_layers=36`, `hidden_size=2048`, `num_attention_heads=16`, `num_key_value_heads=2` (NOT 28 layers / 12 heads!).
- **DO NOT** call `replay_engine.run_shared_prefix_item` (which hardcodes `range(20, 28)` and `[:12]` heads!). Build directly on `SparseQwenEngine` (which is already layer/head-agnostic!).
- Parameterize late layers dynamically: `late_start = round(0.714 * n_layers)` (for 28 layers -> `20..27`; for 36 layers -> `26..35`, matching the top ~28% layer fraction), using ALL `engine.heads` query heads!
- **VRAM Guard for 11 GB RTX 2080 Ti (`node007`)**:
  - `Qwen2.5-3B-Instruct` BF16 weights ≈ `6.17 GB`.
  - Prefix KV cache at 16K tokens for 3B (`36 layers × 2 kv_heads × 128 head_dim × 2 (K,V) × 2 bytes`) ≈ `0.56 GB`.
  - Use `torch.cuda.set_per_process_memory_fraction(min(0.92, 10.4 * 2**30 / props.total_memory), device)` (or configurable `--max-vram-gb`), `q_chunk` streaming in `SparseQwenEngine._causal_prefill` (already SM75-safe!), `torch.inference_mode()`, and **explicitly delete each item's `PrefixState` / prompt KV after each item + `torch.cuda.empty_cache()`** if needed, plus never hold two backbones on GPU simultaneously!
  - Let's also allow `--chunk-size` logging and print peak allocated + peak reserved VRAM after every item!
  - **NOTE on `SparseQwenEngine` BF16 `prefill_prefix` intermediate peaks on 3B 16K**: Verify we don't accidentally materialize `[1, 16384, 11008]` MLP intermediate tensors in full! `Qwen2` MLP at `seq_len=16384, intermediate_size=11008, bf16` is `16384 * 11008 * 2 ≈ 344 MiB` per tensor (`~1.0 GB` peak during SwiGLU). `6.17 + 0.56 + 1.0 + 0.5 ≈ 8.2–9.0 GB` total — fits comfortably on 11 GB 2080 Ti! Still, if `prefill_prefix` runs full `16384` tokens through all 36 layers at once, keep an optional `--prefill-chunk` fallback helper (local to `diag_qwen3b_ceiling.py`, NOT editing `sparse_qwen.py`!) or pass `SparseQwenEngine` cleanly and document exact chunked forward behavior if `seq_len > 8192` — **making sure chunked prefill matches single-shot prefill bit-for-bit up to BF16 rounding (same RoPE positions, same causal prefix KV)!** That guarantees zero OOM surprises on 11 GB 2080 Ti!

Two suites via `--suite`:
- `--suite ku`:
  - Loads `LongMemEval-KU` (`--lengths 8192 16384`, `prompt_mode="chat"`, `page_size=64, local_window=512, sink_pages=1, top_k=16, obs_window=32, max_new_tokens=64`, optional `--max-items` for canary).
  - Arms: `full_kv`, `S` (SnapKV `K=16`), `Q` (Quest `hier_tree K=16, d=2, beam=32`), `Oold` (evict earlier evidence pages from SnapKV pool, `K=16`), `Orole_replay_k16` (role-aware evaluator ceiling using `open_domain_policy.classify_temporal_role` on question text or optional `--roles-json`: `current` evicts earlier, `previous`/`initial` excludes latest, `compare` keeps both-span anchors + SnapKV refill to `K=16`).
  - Scores using `metrics.score_longmemeval_item` (`ans_substr_num`, `ans_substr`, `token_f1`, `token_recall`, `latest_evidence_recall`, `all_evidence_recall`, `stale_only_hit`), plus `prefix_digest` invariance check, paired `Fix/Loss/Net` vs `full_kv` and vs `S`, `peak_vram_mb`, `wall_sec`, and `SCHEDULEURM_PROGRESS`.
  - Also supports optional `--model-path tiny` for CPU smoke tests!
- `--suite r6`:
  - Evaluates `r6_retained` and `r6_evicted` at `--lengths 16384` (`split="test"`, `n_pairs=64` default, `--max-items` for canary, `seed=1`, `prompt_mode="raw"`, `top_k=1`, `dense_early_layers=0`, `max_new_tokens=12`).
  - Arms: `full_kv`, `oracle_page` (`K=1`), and replayed 1.5B `MEIS b1_symtree` routes (`s1`, `s2`, `s3`):
    - Accepts `--routes-json` pointing to `hegelkv/runs/t5_open_domain/r6_parity.json`: replays exact `selected_page` for matched `(benchmark, length, pair_id, world, seed)` after **strictly asserting `prefix_sha256` and `question_sha256` match**!
    - For any `(benchmark, length)` cohort NOT present in `--routes-json` (e.g., `r6_evicted 16384`), if `--r6-1p5b-model-path` and `--ckpts-dir` are supplied, computes the 1.5B `b1_symtree_s{1,2,3}` routes **FIRST** (using `del model.layers[13:]`, `batch=1` encode, then frees 1.5B completely and calls `torch.cuda.empty_cache()` **before** loading 3B!). Save computed routes alongside outputs (`computed_r6_routes.json`).
  - Reports `paired_route`, `paired_generation`, `mean_generation`, `stale_copy_rate`, `prefix_digest` invariance, `peak_vram_mb`, `wall_sec`, and `SCHEDULEURM_PROGRESS`.

### 5. `hegelkv/tests/test_kvbind_nl.py`
Comprehensive fast CPU-safe (+ optional CUDA) unit test suite with **7 core tests**:
1. `test_synth_nl_disjoint_splits_and_no_lme_leak`: verifies zero domain/template/value overlap across `train`/`val`/`test`, balanced role counts, hard negative presence, exact ChatML markers, and zero overlap with forbidden sentinel tokens (and if `longmemeval_s_cleaned.json` is not present locally, tests the built-in anti-leak check without failing).
2. `test_truncated_qwen_layer_drop_equivalence`: builds a tiny `Qwen2Model` (`num_hidden_layers=24, hidden_size=16, num_attention_heads=2, num_key_value_heads=1`), verifies `load_truncated_qwen_backbone` deletes layers `21..23` (`len(layers) == 21`) and produces identical `L12` and `L20` hidden states (within `1e-5` FP32) to the untruncated 24-layer model, plus verifies row-by-row `batch=1` encoding matches batched encoding.
3. `test_kvbind_nl_causal_write_invariance`: perturbs future units `t > cut` and confirms write gates (`alpha_live`, `alpha_init`), `M_live`/`M_init` snapshots up to `cut`, `overwrite_logit[:cut+1]`, and `supersede_logits[:cut+1, :cut+1]` remain identical (`atol=1e-5`) for all 3 variants (`wy_hier`, `pairwise`, `wy_current_only`).
4. `test_kvbind_nl_annotation_permutation_invariance`: ensures the public inference path (`eval_zeroshot` routing helper / `PublicDocInput`) ignores any evaluator metadata and produces identical outputs under shuffled/redacted annotation fields and unchanged outputs on identical public tokens/features.
5. `test_kvbind_nl_zero_gate_noop_and_budget`: constructs an episode where `max(stale_prob_page) < act_thresh`, verifies `activated == False`, `noop == True`, exact zero score delta (`all == 0.0`), empty `excluded_pages`, and verifies active modulation respects fixed page budget `K` (no duplicate or ineligible pages).
6. `test_kvbind_nl_grad_checkpoint_false_backward`: runs forward + `compute_kvbind_nl_loss` + `backward()` for ALL 3 variants (`wy_hier`, `pairwise`, `wy_current_only`) verifying default `grad_checkpoint is False`, finite losses, and non-zero finite gradients on all key learnable parameters (`mode_w_chunk_wy` path included for `wy_hier` and `wy_current_only`).
7. `test_diag_qwen3b_ceiling_tiny_helpers`: runs lightweight tiny-model smoke checks for `diag_qwen3b_ceiling.py` verifying dynamic 36-layer-style late-layer calculation (`round(0.714 * n_layers)`), `prefix_digest` invariance, chunked prefill helper equivalence vs single-shot prefill, and `Orole_replay_k16` role-conditioned slate selection with valid fixed budget `K`.

## Verification & Final Report
- Run `python3 -m py_compile` on all 5 new files.
- Run `pytest -q hegelkv/tests/test_kvbind_nl.py` on **CPU** (do NOT touch CUDA/GPU!).
- Verify `git status -s` shows **ONLY** the 5 new files added (plus pre-existing `M hegelkv/r6_qwen_adapter.py` untouched — do NOT commit or touch it!).
- End with a concise English summary listing exact file paths, line counts, test results, and any design notes/assumptions for Neon's Tier-L audit and remote `jtl311linux` `GPU1` CUDA pytest.
