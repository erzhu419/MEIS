Please respond strictly in **English**.

# Neon Surgical Harness Prompt — MEIS v3 Task-2 Open-Domain Routing (`Candidate D + A + Final-Token Replay + 96-Head Telemetry`), R6 Single-Backend Parity, and R6 Deterministic State-Matched Control

Read the authoritative design specs first (in full where relevant):
- `workflow/01_v3_hegel_kv/attachments_turn5/MEIS_T5_Relay.md`
- `workflow/01_v3_hegel_kv/attachments_turn5/MEIS_T5_matrix.json`
- `hegelkv/sota_bench/sparse_qwen.py`
- `hegelkv/sota_bench/datasets.py` (READ ONLY — DO NOT MODIFY)
- `hegelkv/sota_bench/metrics.py` (READ ONLY — DO NOT MODIFY)
- `hegelkv/sota_bench/run_sota_eval.py` (READ ONLY unless strictly unnecessary — prefer NOT touching it)
- `hegelkv/r6_qwen_adapter.py` (READ ONLY — inspect `build_r6_public_batch`, `_qwen_pair`, `load_r6_checkpoint`)
- `hegelkv/tests/test_sota_bench.py` (READ ONLY — must stay 8/8 green)

## Hard Operational & Boundary Rules (FAIL CLOSED)
1. **ZERO local GPU/CUDA execution and ZERO local Qwen/pytest runs.** Do NOT invoke `pytest`, `torch.cuda`, or load any real Qwen model locally (only lightweight syntax checks like `python3 -m py_compile` are allowed locally). Remote CUDA pytest and GPU runs happen in Step 2/3 on our remote GPU cluster.
2. **Strict File Whitelist** — You may ONLY modify or create these 6 files:
   - MODIFY (minimal, 100% backwards-compatible hooks ONLY): `hegelkv/sota_bench/sparse_qwen.py`
   - CREATE: `hegelkv/sota_bench/open_domain_policy.py`
   - CREATE: `hegelkv/sota_bench/replay_engine.py`
   - CREATE: `hegelkv/sota_bench/run_t5_matrix.py`
   - CREATE: `hegelkv/sota_bench/aggregate_t5_matrix.py`
   - CREATE: `hegelkv/tests/test_t5_open_domain.py`
3. **Frozen Boundaries (0 diff)**: Do NOT modify `remapkv/`, `hegelkv/interface.py`, `hegelkv/__init__.py`, `hegelkv/modules/`, `hegelkv/sota_bench/datasets.py`, `hegelkv/sota_bench/metrics.py`, or `hegelkv/tests/test_sota_bench.py`.
4. **100% Annotation-Blind Inference**: `open_domain_policy.py` MUST NEVER receive, import, or inspect `question_id`, `gold_answer`, `evidence_spans`, `latest_evidence_pages`, `earlier_evidence_pages`, `answer_session_ids`, `has_answer`, `raw_r6_pair` labels, or packing provenance. All oracle builders (`Oold`, `Onear`, `Orand`) and 96-head evaluation telemetry live strictly on the evaluator side (`replay_engine.py` / `run_t5_matrix.py`) and share zero parameters with the policy.
5. **No Answer-Lexicon Hardcoding & Locked Thresholds**: Lock the exact `MEIS_T5_Relay.md` §3 constants (`s_ij >= 0.65`, `min(r_i, r_j) >= 0.35`, competing-slot margin `>= 0.05`, `log(4)` attenuation cap, `10 + 2 + 4 = 16` bundle budget, `oracle_seed = 41028`, `bootstrap_seed = 41028`). Do NOT add any LongMemEval-specific keyword/entity/answer hacks.
6. **Memory Safety (`<= 12 GB` VRAM, batch=1, 16K)**: Keep the pre-Ampere SM75 chunked `_causal_prefill` path intact; NEVER store full `[1, 16384, D]` hidden tensors; pool `[N_units, D]` FP32 summaries on the fly during prefill; accumulate FP32 post-softmax attention masses on device without materializing attention history.

---

## Detailed Specification per File

### 1. `hegelkv/sota_bench/sparse_qwen.py` (Minimal Backwards-Compatible Hooks)
Keep every existing public signature and default behavior identical (all 8 tests in `test_sota_bench.py` must remain green). Add:
- `PrefixState` optional fields (default `None`):
  - `unit_l12: Tensor | None = None` (`[N_units, D]`, FP32, layer-normed then L2-normalized)
  - `unit_l20: Tensor | None = None` (`[N_units, D]`, FP32, layer-normed then L2-normalized)
  - `unit_valid: Tensor | None = None` (`[N_units]`, bool)
  - `backend_path: str = "unknown"` (e.g. `"ampere_gqa"` vs `"sm75_chunked"` vs `"cpu"`)
- `prefill_prefix(..., capture_unit_spans: Sequence[tuple[int, int]] | None = None)`:
  - At decoder block indices `i == 11` (L12) and `i == 19` (L20) (guard gracefully when `len(decoder.layers) <= 19`, e.g. tiny tests), immediately after `hidden = self._finish(layer, hidden, attended)` (handling both non-compacted and compacted `visible` indices accurately by mapping physical `[lo, hi)` spans through `visible` if present!), pool the **last up to 8 visible tokens** in each span in FP32, apply `F.layer_norm(v, (v.shape[-1],))` then `F.normalize(v, dim=-1, eps=1e-6)`, and store only `[N_units, D]` FP32 tensors. Never keep `[1, T, D]` layer outputs.
- `prefix_digest(state: PrefixState) -> str`:
  - Deterministic SHA-256 hex digest covering `prefix_len`, `page_size`, `n_remote`, `excluded_pages`, `eligible_page_ids`, `visible_tokens`, `fixed_tokens`, `next_position`, and full byte contents of every layer's `k`, `v`, `k_min`, `k_max`, `mean_k` (moved via `.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()` — handle BF16/FP16/FP32 safely!).
- On-device FP32 post-softmax attention-mass accumulator inside `_online_attention`:
  - Accept optional `eval_token_masks: tuple[Tensor, Tensor] | None = None` (`(latest_mask, earlier_mask)`, each `[prefix_len]` bool on device; remote-eligible tokens are tracked from `pages` / `fixed_tokens` / `visible_tokens`).
  - When provided, compute right after `weights = (scores * ...).softmax(-1)` (BEFORE multiplying by `V`):
    - `m_latest`: `[H_q, Q]` FP32 sum of attention mass over tokens where `latest_mask` is True (works identically for dense `pages=None` AND sparse gathered remote `pages`, with sink/local/online tokens remaining in the softmax denominator!).
    - `m_earlier`: `[H_q, Q]` FP32 sum of attention mass over tokens where `earlier_mask` is True.
    - `m_remote`: `[H_q, Q]` FP32 sum of attention mass over ALL remote-eligible tokens (excluding sink/local/online).
  - Return `(result, mass_dict)` when an internal accumulator is active, preserving the exact existing return signature for callers that don't pass it!
- Clean hooks on `_Online` / `SparseQwenEngine` (all optional, default `None`):
  - `custom_static_pages: dict[int, Tensor] | None = None` (per-layer `[1, H_q, 1, K]` overrides static SnapKV pages).
  - `quest_leaf_rerank_fn: Callable[[int, Tensor, Tensor, Tensor], Tensor] | None = None` (called at depth 0 of `_beam_search` on decode calls only when `prompt == False`; receives `(layer_idx, leaf_pages, leaf_scores, valid_mask)` and returns reordered/selected `[1, H_q, Q, K]` pages strictly from the reachable leaves — also track pruned-anchor counts cleanly via optional callback/counter).
  - Optional capture of raw pre-top-K SnapKV `importance` (`[1, H_q, n_remote]` FP32, indexed by `0..n_remote-1`), dense prompt `kv` (`dict[int, tuple[Tensor, Tensor]]`), and question L12/L20 summaries (`q_l12`, `q_l20`, pooled over caller-supplied content token range `(q_lo, q_hi)`).
  - Helper `capture_question_pass(state, question_ids, *, q_content_span=None, obs_window=32, top_k=16, dense_early_layers=0, eval_token_masks=None)` that runs the **single unchanged dense SnapKV question pass** once and returns:
    - `base_logits` (`[1, 1, vocab]` last-token logits)
    - `prompt_kv` (`dict[int, tuple[Tensor, Tensor]]`, per-layer online K/V of shape `[1, H_kv, Q_len, D]`)
    - `raw_importance` (`dict[int, Tensor]`, per-layer `[1, H_q, n_remote]` FP32)
    - `stock_static_pages` (`dict[int, Tensor]`, per-layer `[1, H_q, 1, min(top_k, n_eligible)]`)
    - `q_l12`, `q_l20` (`[D]` FP32 unit-normalized summaries on `q_content_span` or full `question_ids`)
    - `t0_dense_mass` (if `eval_token_masks` provided)

### 2. `hegelkv/sota_bench/open_domain_policy.py` (NEW — 100% Annotation-Blind)
- Define frozen dataclass `PublicDocInput`:
  - `prefix_ids: list[int]`, `question_ids: list[int]`, `page_size: int`, `local_window: int`, `sink_pages: int`, `n_remote: int`, `eligible_page_ids: list[int]`, `top_k: int`
  - Optional pre-extracted `unit_spans`, `unit_l12`, `unit_l20`, `q_l12`, `q_l20`.
- `parse_public_units(tokenizer, prefix_ids, page_size, n_remote, eligible_page_ids) -> list[PublicUnit]`:
  - Decode token chunks WITH exact token offsets (prefer fast tokenizer `offset_mapping`, or deterministic token-by-token decode tracking exact token index boundaries so every character range maps back to exact token indices!).
  - Detect `[Session <date>]` headers and `User:` / `Assistant:` turns.
  - Split long turns at sentence boundaries into `<= 64`-token units.
  - If NO `[Session ...]` / `User:` markers exist (e.g., `NoLiMa` book snippets), automatically fall back to paragraph/sentence segmentation (ZERO dataset name checks!).
  - Mark `can_write=True` ONLY for explicit `User:` assertions (or affirmative first-person prose statements in unstructured mode); reject questions (`?`), quotes (`"..."`), negated/hypothetical updates (`"if"`, `"would"`, `"might"`, `"didn't"`, `"not"`), and ambiguous multi-entity sentences as overwrite candidates.
  - Compute exact `page_weights: dict[int, float]` where `w_{ip} = (tokens of unit i on eligible page p) / max_q(tokens of unit i on eligible page q)` for eligible remote pages `p`.
- `extract_raw_question(tokenizer, question_ids) -> tuple[str, tuple[int, int]]`:
  - Extract the raw user question strictly BEFORE trailing wrapper instructions (`"Provide only the concise"`, `"Return only the final answer"`, `<|im_end|>`, `\nAnswer:`), stripping leading `"\nQuestion (as of ...): "` / `"Question: "` header wrappers so temporal intent parsing reads ONLY the true question (NEVER the system wrapper `"most up-to-date"`!).
  - Also return token span `(q_lo, q_hi)` covering the true question tokens inside `question_ids`.
- Slot-vs-value extraction & semantic revision pair detector (exact `MEIS_T5_Relay.md` §3 formulas):
  - Mask typed value spans (currency `$...`, times `HH:MM`/`am`/`pm`, durations/counts/numbers/ordinals/number-words, dates, percentages, and capitalized non-initial proper names) -> `(slot_terms, value_type, normalized_value)`.
  - Remove stopwords and generic update verbs (`switched`, `changed`, `updated`, `moved`, `now`, `currently`, `recently`, `actually`, `previously`, `formerly`, `used to`, etc.) from `slot_terms`.
  - Compute **visible-history-only IDF** over all units indexed so far at chronological position `t` (never peeking ahead!).
  - $C(a, b) = 0.5 * ((1 + \cos(a_{L12}, b_{L12})) / 2 + (1 + \cos(a_{L20}, b_{L20})) / 2)$. (If `l20` is absent on tiny test models, use `l12`.)
  - $J(a, b) = \text{IDF-weighted Jaccard}(\text{slot}_a, \text{slot}_b)$.
  - $r_i = 0.6 C(q, i) + 0.4 J(q, i)$, $s_{ij} = 0.55 C(i, j) + 0.45 J(i, j)$.
  - For each writable unit `j`, inspect up to 4 preceding distinct-session writable neighbors `i` (`session_idx(i) < session_idx(j)`) sharing at least 1 nontrivial slot term. (Check all earlier writable units in tiled numpy/torch blocks of 64, keep top 4 by slot/cosine overlap; report scan count separately from `K`.)
  - Require: distinct ordered sessions, `>= 1` nontrivial shared slot term, consistent referent (shared owner/subject/pronoun fallback), `s_{ij} >= 0.65`, `min(r_i, r_j) >= 0.35`, and `>= 0.05` margin over the second-best eligible antecedent *slot* score (ignoring duplicates of the same slot).
  - Track per-slot `(initial_unit, prev_distinct_unit, latest_unit)`. Select the single highest `s_{ij} * min(r_i, r_j)` pair per question (`max_pairs=1`).
  - Replacement evidence indicator `I_replace ∈ {0, 1}`: `1` iff comparable differing value of same `value_type` (or conflicting location/status phrase) AND explicit replacement/update/current-state cue (`now`, `updated`, `changed`, `moved`, `switched`, `new`, `actually`, `instead`, `beat`, `reached`, `currently`, `so far`, `recently`, etc.), and NOT a duplicate/reaffirmation/complementary attribute.
  - Suppression gate: `g = clip((s_ij - 0.65) / 0.25, 0, 1) * clip((min(r_i, r_j) - 0.35) / 0.25, 0, 1) * I_replace`.
  - Bundle activation: `activated = (pair is not None)`.
- 4-state temporal role classifier (`classify_temporal_role(raw_question) -> str`):
  - Resolve `compare` FIRST (`"before and after"`, `"change from"`, `"changed"`, `"difference"`, `"from ... to"`, `"compare"`, `"originally ... now"`, `"both"`).
  - Then `initial` (`"originally"`, `"first"`, `"initially"`, `"at first"`, `"when i first"`, `"started"`).
  - Then `previous` (`"previously"`, `"previous"`, `"prior"`, `"before"`, `"used to"`, `"former"`, `"last time"`, `"earlier"`, `"as of <date>"` when ambiguous/dated).
  - Then `current` (clear current-state phrasing, e.g., `"now"`, `"currently"`, `"most recent"`, `"latest"`, `"today"`, `"so far"`, `"what is my"`, `"where did ... move"`, `"what was my personal best"`, etc.).
  - Otherwise `ambiguous` (including unknown explicit `as of` dates; never suppress on `ambiguous`).
- Per-head exact-budget (`K = min(top_k, len(eligible))`) page-allocation builders:
  - `build_arm_A_pages(raw_importance, eligible_ids, top_k, detection) -> dict[int, Tensor]`:
    - If `not detection.activated` or `detection.g <= 0` or `detection.role != "current"`: return exact unmodified top-K of `raw_importance` (exact identity path, tie-preserving!).
    - Else penalize eligible pages `p` in `old_page_weights` that do NOT overlap `new_pages` (protect mixed pages!): `b' = log(eps + I) - log(4.0) * g * w_old_p`, select top-K unique eligible pages.
  - `build_arm_D_pages(raw_importance, eligible_ids, top_k, detection, units, mode="RD") -> dict[int, Tensor]`:
    - `mode in {"RD", "D", "RC", "RX"}`.
    - If `not detection.activated`: return exact unmodified top-K of `raw_importance`.
    - For `RX`: swap `old_unit` and `new_unit` (keep same pair, `g`, `K`, and trigger!).
    - Choose target witness spans:
      - `current`: `(new, old)`, neighbor split `(3, 1)` (3 for new, 1 for old)
      - `previous`: `(prev_or_old, new)`, neighbor split `(3, 1)` (3 for prev, 1 for new)
      - `initial`: `(init_or_old, new)`, neighbor split `(3, 1)`
      - `compare` / `ambiguous`: `(new, old)`, neighbor split `(2, 2)`
      - `RC` (time-neutral symmetric control): always `(2, 2)` split and zero soft suppression penalty!
    - Within each version's eligible remote pages, nominate 1 witness page (highest per-head raw `I`). Deduplicate if shared/empty.
    - Reserve up to 4 same-session neighbor pages (`±1`, then `±2`, prioritizing adjacent turn pages, tie-breaking by raw `I`) respecting the split above (and reallocating unused slots within the 4 if one side lacks eligible neighbors).
    - Fill all remaining slots up to exact `min(top_k, len(eligible))` from the native per-head ranking (applying `A`'s bounded `log(4)` soft penalty ONLY to non-witness earlier pages in `RD`/`D` when `role == "current"` and `g > 0`, or to non-witness swapped-earlier pages in `RX`). Deduplicate before charging!
    - Assert every output tensor has shape `[1, H_q, 1, K_eff]`, unique valid eligible page IDs, exact `K_eff`.
  - `make_qd_leaf_rerank_fn(...)`:
    - Returns `(rerank_fn, stats_dict)` where `rerank_fn(layer_idx, leaf_pages, leaf_scores, valid_mask)` applies `D`'s bundle priority strictly among the ALREADY-REACHED depth-0 leaves of `Quest-HierTree`, logging `n_anchor_checks` and `n_anchors_pruned` (never scanning missed remote pages!).

### 3. `hegelkv/sota_bench/replay_engine.py` (NEW — Evaluator-Side Shared-Prefix Rollout & 96-Head Telemetry)
- Implement `run_shared_prefix_item(engine, item, *, benchmark, arms, top_k=16, max_new_tokens=32, obs_window=32, snap_dense_early_layers=0, quest_dense_early_layers=2, quest_beam=32, oracle_seed=41028) -> dict[str, dict]`:
  1. Parse public units strictly via `open_domain_policy.parse_public_units(...)` (NO annotation access!).
  2. Call `state = engine.prefill_prefix(item.prefix_ids, capture_unit_spans=unit_spans)`. Record `hash_before = prefix_digest(state)` and verify `hash_after == hash_before` after EVERY arm!
  3. Run `qpass = engine.capture_question_pass(state, item.question_ids, q_content_span=q_span, obs_window=obs_window, top_k=top_k, dense_early_layers=snap_dense_early_layers, eval_token_masks=eval_masks)`.
     - Build `eval_masks` ONLY for evaluator-side telemetry (on KU: `latest_evidence_pages`, `earlier_evidence_pages`; on NoLiMa: `gold_needle_pages`, empty earlier mask). NEVER pass `eval_masks` to `open_domain_policy`!
  4. Build `detection = detect_revision(public_doc, qpass)` once (shared across `A, D, R0, RC, RD, RX, QD`!).
  5. Run requested arms sequentially reusing `state` and `qpass` with fresh online caches (zero cross-arm state mutation):
     - Decode-only SnapKV arms (`S`, `A`, `D`): emit `base_logits.argmax(-1)` as token 0, then continue greedy decode with the arm's static pages seeded from `qpass.prompt_kv`. Assert `A.token_ids[0] == S.token_ids[0]` and `D.token_ids[0] == S.token_ids[0]`!
     - Replay SnapKV arms (`R0`, `RC`, `RD`, `RX`): if `not detection.activated`, return exact `S` result with `noop=True`. If active, create fresh `_Online`, seed prompt KV excluding ONLY the last row (`k[:, :, :-1, :]`, `v[:, :, :-1, :]`), install arm's static pages, replay `question_ids[-1:]` at exact original absolute position `state.prefix_len + len(question_ids) - 1` with `d=0` capturing `t0` FP32 attention telemetry, emit replayed first answer token, and greedily decode remaining tokens (capturing natural `t1` on the second decode step if not EOS, AND a separate `t1_aligned` telemetry probe feeding `S`'s first generated token!).
     - Quest arms (`Q`, `QD`): stock `quest_hiertree` (`d=2, beam=32, K=16`) and `QD` (same online prompt, decode-only depth-0 reachable-leaf rerank when `detection.activated`).
     - Evaluator-only Oracle arms (`Oold`, `Onear`, `Orand` — KU only, strictly separated helper functions, NEVER called by policy):
       - `Oold`: dense prompt unchanged; exclude annotated earlier-only eligible pages at decode SnapKV selection and backfill to `K=16`.
       - `Onear`: sparse final-prompt replay (`d=0` on replay) with up to 8 anchors (up to 4 per marked version by unmodified SnapKV rank, extra marked pages up to 8), filled to exact `K=16` with nearest chronological within-session neighbors then native pages.
       - `Orand`: identical anchors & replay as `Onear`, filled to exact `K=16` uniformly at random from remaining eligible pages without replacement (`random.Random(oracle_seed + stable_item_hash)`).
  6. Compute frozen evaluator scores (`score_longmemeval_item` / `score_nolima_item`) + **non-saturating 96-head telemetry** (layers `20..27`, heads `0..11`, macro-averaged per item!):
     - `slate_hit_latest`, `slate_recall_latest`, `slate_precision_latest`, `slate_cap_recall_latest`
     - `slate_hit_earlier`, `slate_recall_earlier`, `slate_precision_earlier`, `slate_cap_recall_earlier`
     - `same_head_dual_coverage`, `harmonic_mean_recalls`, `changed_slate_frac` (vs `S`)
     - `attn_mass_latest`, `attn_mass_earlier`, `attn_mass_remote`, `attn_margin_current` (`m_N - m_O`), `attn_margin_role` (flipped sign for `previous`/`initial`, `min(m_N, m_O)` for `compare`) at `t0`, `t1`, and `t1_aligned`.
     - Verify `0` NaN/Inf in all floats.

### 4. `hegelkv/sota_bench/run_t5_matrix.py` (NEW)
CLI supporting 3 modes:
- `--mode matrix`: loads `workflow/01_v3_hegel_kv/attachments_turn5/MEIS_T5_matrix.json`, constructs the FULL dataset list (`load_longmemeval_ku_items` or `load_nolima_items`, `prompt_mode="chat"`) BEFORE sharding by `lane`'s `loader_indices` (or `--max-items N` for canary!). Runs `run_shared_prefix_item` once per item for all requested `--arms`, verifies prefix SHA-256 invariance, writes per-arm JSONL + shard summary JSON (`commit_sha`, `backend_path`, `device_name`, `peak_vram_mb`, `wall_sec`, `detector_stats`, prefix/question SHA-256 digests). Emit `SCHEDULEURM_PROGRESS` per item.
- `--mode r6_parity`: Lane 8 single-backend replay of `r6_retained 16K` and `r6_evicted 4K` (`test`, `n=64` pairs): for each world, build ONE `PrefixState`, run `Oracle-Page` AND `MEIS b1_symtree` (`seeds 1, 2, 3`, checkpoints at `hegelkv/runs/sota_bench/ckpts/b1_symtree_s{1,2,3}/ckpt.pt`) on the exact same GPU/backend/state, verify `code_score_mismatch_worlds == []` wherever `forced_pages` match (`|G_MEIS - G_Oracle| <= 1 - R_MEIS`), and log exact token-ID mismatches and device/backend metadata.
- `--mode r6_state_control`: Lane 9 deterministic public entity→vault-address dictionary comparator on `r6_retained` & `r6_evicted` (`4K` & `16K`, `test`, `n=64` pairs) using ONLY redacted public text from `build_r6_public_batch` / `pair` (initial registry + operative notice with payload digits redacted, joined to redacted vault→page directory — ZERO gold pages or payload digits!), feeding `K=1` page to the exact same frozen Qwen reader. Also run and report:
  - `neutral_notice` sanity control (operative notice replaced by neutral page -> paired route & gen must drop near 0)
  - `swapped_notice` sanity control (world 0/1 notices swapped -> selected vault/page follows the swapped notice)
  - Charge exact dictionary bytes and parse ops!

### 5. `hegelkv/sota_bench/aggregate_t5_matrix.py` (NEW)
- Reads all shard JSONLs from `--runs-dir` (plus Lane 8 & Lane 9 JSONs), joins strictly by `(length, question_id)` for KU and `(length, loader_index)` for NoLiMa, checks exact item counts (`75` @ KU-8K, `78` @ KU-16K, `100` @ NoLiMa-4K, `100` @ NoLiMa-16K), verifies `0` NaN/Inf and `0` prefix-hash mismatches.
- Computes:
  - Exact two-sided McNemar test (`mcnemar(w, l)`) for every key paired contrast (`RD - S`, `RD - R0`, `RD - RC`, `RD - RX`, `D - A`, `QD - Q`, `Onear - Orand`, `Oold - S`, `R0 - S`)
  - 10,000-rep question-level paired bootstrap 95% CIs (`seed=41028`) for `ΔF1` and `ΔSubNum`
  - Common-75 ID slice across KU 8K & 16K
  - Historical vs current vs compare vs ambiguous role-slice breakdown
  - Full 96-head non-saturating slate & FP32 attention-mass margin tables (`t0`, `t1`, `t1_aligned`)
  - NoLiMa remote-eligible vs local/mixed needle breakdown & exact lost-correct count vs `S`
  - Programmatic evaluation of every frozen `MEIS_T5_Relay.md` §4 Go/No-Go gate
  - Lane 8 single-backend R6 parity table & Lane 9 deterministic state-matched control table
- Writes `workflow/01_v3_hegel_kv/30_t5_open_domain_and_parity_scoreboard.md` and `30_t5_open_domain_summary.json`.

### 6. `hegelkv/tests/test_t5_open_domain.py` (NEW — Must Pass on Remote CUDA `jtl311linux:GPU0`)
Using the tiny random-weight 28-layer Qwen2 from `run_sota_eval._load_model("tiny", ...)`, write comprehensive deterministic tests for all 9 invariants:
1. `test_annotation_permutation_invariance`: permuting/corrupting `gold_answer`, `question_id`, `evidence_spans`, `latest_evidence_pages`, `earlier_evidence_pages` yields bitwise identical policy detection, slates, and generated token IDs.
2. `test_prefix_kv_digest_immutability`: `prefix_digest(state)` is bitwise identical before and after running `S, A, D, R0, RC, RD, RX, Q, QD, Oold, Onear, Orand`.
3. `test_causal_write_invariance`: perturbing a future turn leaves earlier unit summaries, slot state, and earlier pair proposals unchanged.
4. `test_decode_only_first_token_identity`: `A[0] == S[0]` and `D[0] == S[0]` on synthetic multi-session KU fixtures (even when `activated == True` and `g > 0`).
5. `test_dense_final_token_replay_identity`: replaying `question_ids[-1:]` with `pages=None` (dense) matches the saved dense last-prompt logits within `1e-4` (FP32) / `1e-2` (BF16).
6. `test_zero_gate_exact_noop`: when `not detection.activated`, `A`, `D`, `R0`, `RC`, `RD`, `RX` produce exact identity slates and token IDs matching `S`.
7. `test_budget_dedup_eligibility_invariants`: every arm returns exact `min(K, n_eligible)` unique valid eligible remote page IDs (zero duplicates, zero sink/local/excluded pages).
8. `test_fp32_attention_mass_conservation`: `0 <= m_latest, m_earlier <= m_remote <= 1.0 + 1e-5` and disjoint `m_latest + m_earlier <= m_remote + 1e-5`, with nonzero mass when evidence pages are in the slate.
9. `test_r6_state_control_neutral_and_swapped`: deterministic public dictionary hits 100% route accuracy on valid R6 pairs (reading zero gold labels/payload digits!), collapses to 0% paired on `neutral_notice`, and follows the swapped target on `swapped_notice`.

---

## Final Check Before Finishing
Run `python3 -m py_compile` on all 6 files, verify `git diff 6b63f81 -- remapkv/ hegelkv/interface.py hegelkv/__init__.py hegelkv/modules/` is EMPTY and `git diff -- hegelkv/sota_bench/datasets.py hegelkv/sota_bench/metrics.py` is EMPTY, and write a concise English report to `workflow/01_v3_hegel_kv/29_t5_codex_build_report.md` listing every changed file, key design decisions, and anything deferred or needing attention during Step-2 remote CUDA pytest.
