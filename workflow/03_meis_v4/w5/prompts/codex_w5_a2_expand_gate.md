You are Codex (`gpt-6.3-astra @ ultra`) implementing **MEIS v4 Wave 5 — Worker A2 (`gate` & `expand`)**.
Respond in concise **English**.

### Repository & Worktree
- Working directory: `/home/erzhu419/mine_code/MEIS/.meis_v4_wt`
- Base commit: `4bf76e5` (branch `meis-v4-deep-exploration`)
- Read-only references you may inspect (DO NOT MODIFY):
  - `workflow/03_meis_v4/w4/attachments/MEIS_v4_Wave5_dispatch.md` (Section 2)
  - `hegelkv/v4/w4/expansion.py`
  - `hegelkv/v4/w4/postings.py`

### Strict File Whitelist (ONLY create/edit these files)
1. `hegelkv/v4/w5/gate.py`
2. `hegelkv/v4/w5/expand.py`
3. `tests/v4/w5/test_w5_expand_gate.py`

### Hard Boundaries
- **DO NOT** modify anything outside the whitelist (do NOT touch `hegelkv/v4/w5/{__init__.py,contracts.py,postings.py}` or `hegelkv/v4/w4/*`).
- Because Worker A1 writes `hegelkv/v4/w5/postings.py` concurrently, do NOT fail to import if `w5/postings.py` isn't finished during your test run — duck-type on the posting store interface (`num_pages`, `df`, `avg_page_len`, `offsets`, `posting_pages`, `posting_tfs`, `_page_lengths`, plus optional `term_page_contributions` and `score_weighted_terms_bm25`) and import `_is_content_term` / `SparsePostingStore` from `hegelkv.v4.w4.postings` in tests/fallbacks!
- **No reader-answer feedback**, **no third expansion pass**, **no generated cues ever enter the reader**.
- **No item/suite/gold metadata** may enter the gate or expander.

### Exact Requirements

#### 1. `hegelkv/v4/w5/gate.py`
Implement the exact Turn 12 lexical concentration routing heuristic:
- `@dataclass(frozen=True) class GateDecision`:
  - `strong: bool`
  - `empty: bool`
  - `c1: int` (distinct normalized non-stopword query words supported within the top lexical page, counting subword fragments once!)
  - `p_value: float` (`(1 + count(shifted_max >= real_max)) / 32.0` for colocation gate; `0.0` or `1.0` sentinel for max-IDF gate)
  - `real_max: float`
  - `top_page: int | None`
  - `n_ties_at_max: int`
  - `shifted_maxima: tuple[float, ...]` (length 31 for colocation, empty for max-IDF)
  - `n_trials: int`
  - `gate_ms: float`
  - `mode: str` (`"colocation"` or `"max_idf"`)
  - `supported_words: tuple[str, ...]`
- `extract_word_page_contributions(store, query_ids, eligible_pages, *, tokenizer=None, k1=1.2, b=0.75) -> tuple[dict[str, dict[int, float]], dict[str, int]]`:
  - If `store` provides `term_page_contributions(...)`, call it directly.
  - Otherwise compute content-only BM25 contributions directly from `store` (`offsets`, `posting_pages`, `posting_tfs`, `df`, `_page_lengths`, `avg_page_len`, `num_pages`) and group multi-subword tokens into a single normalized non-stopword word key (using decoded token boundaries / leading space when `tokenizer` is provided; casefold & strip outer punctuation; skip stopwords & non-content).
  - Return ONLY positive contributions on eligible pages.
- `colocation_gate(word_contribs: Mapping[str, Mapping[int, float]], eligible_pages: Sequence[int], *, seed: int = 601, n_trials: int = 31) -> GateDecision`:
  - Runs strictly on **sparse hit lists** (NOT dense page × term matrices!).
  - If no word has any positive posting on an eligible page, return `GateDecision(strong=False, empty=True, c1=0, p_value=1.0, real_max=0.0, top_page=None, n_ties_at_max=0, shifted_maxima=(), n_trials=n_trials, gate_ms=..., mode="colocation", supported_words=())`.
  - Compute real per-page totals over touched pages only. Pick `top_page` = page with `(real_max, -page)` (stable lowest page ID tiebreak). Count `n_ties_at_max`.
  - `c1`: count of distinct normalized word keys in `word_contribs` having positive contribution on `top_page`.
  - Map each eligible page ID to its index `0 .. M-1` in `sorted(set(eligible_pages))`.
  - For each `trial in range(1, n_trials + 1)`:
    - For each word `w` with sparse hits `[(pos_i, val_i), ...]`:
      - Derive deterministic offset strictly from `SHA-256(f"{seed}|{w}|{trial}")` mod `M` (NEVER Python `hash()`!).
      - Accumulate `val_i` into `shifted_totals[(pos_i + offset) % M]` (sparse dict — preserves each word's histogram, breaks co-location!).
    - Record `shifted_max = max(shifted_totals.values())` (or `0.0` if empty).
  - `p_value = (1 + sum(1 for m in shifted_maxima if m >= real_max - 1e-12)) / (n_trials + 1)`.
  - `strong = (c1 >= 2) and (p_value <= 2.0 / (n_trials + 1))` (with default `n_trials=31`, `p <= 2/32`).
- `max_idf_gate(word_dfs: Mapping[str, int], num_pages: int, *, word_contribs: Mapping[str, Mapping[int, float]] | None = None, threshold: float = 0.01) -> GateDecision`:
  - **S7 ablation**: strong if at least one positive matched word has `df / max(1, num_pages) <= threshold`.
  - Compute `c1`, `real_max`, `top_page`, `n_ties_at_max` consistently if `word_contribs` is supplied.

#### 2. `hegelkv/v4/w5/expand.py`
Implement the exact Turn 12 associative two-step expansion operator:
- Reuse `ASSOC_PROMPTS`, `NULL_PROMPTS`, `is_informative_content_term` from `hegelkv.v4.w4.expansion`.
- `@dataclass(frozen=True) class NullLogitCache`:
  - Keyed strictly by `(model_id, tokenizer_digest, prompt_text, dtype_str)`.
  - Stores CPU `torch.Tensor` (FP32) next-token logits for `NULL_PROMPTS` (and optional conditioned continuation null logits keyed by `(model_id, tokenizer_digest, prompt_text, dtype_str)` — do NOT fit per-item nulls for the base two prompts!).
  - Exposes `cache_bytes` (exact `nbytes` across cached tensors), `build_ms` (one-time init cost reported separately from per-query route time!), and `get_or_compute(key, compute_fn)`.
- Exact lift function `compute_full_vocab_lift(actual_logits: Tensor, null_logits: Tensor, *, clip_max: float = 8.0) -> Tensor`:
  - Works on `[..., 2, vocab]` (or `[vocab]` for single-probe continuation).
  - Computes in FP32/FP64 (FP64 if input is FP64, else FP32):
    - `p = softmax(actual_logits)`
    - `p_max = p.max(dim=-1, keepdim=True).values.clamp_min(1e-30)`
    - `log_p = log_softmax(actual_logits)`
    - `log_p0 = log_softmax(null_logits)`
    - `u = sqrt(p / p_max) * clamp(log_p - log_p0, 0.0, clip_max)`
  - Over the 2 probes: `max_over_probes(u)`.
  - **CRITICAL BUG FIX vs W4**: Score the **FULL vocabulary BEFORE truncation**! Never truncate to top-256 logits before applying archive mask and computing lift!
- Variant aggregation & filtering `select_e1_terms(probe_u: Tensor, *, tokenizer, archive_token_ids: AbstractSet[int], query_words: AbstractSet[str], max_terms: int = 24, wrapper_token_ids: AbstractSet[int] = frozenset()) -> tuple[list[tuple[int, float]], dict[int, float]]`:
  - Iterates strictly over eligible positive novel cues (vectorize with `torch.nonzero(probe_u > 0)` / topk sorted after masking to eligible archive tokens so fast on CPU/GPU!).
  - Aggregate `max` over token variants (leading-space and case variants resolved to normalized word keys — keep the highest-lift posting ID(s) or map each variant to its own posting ID with max lift across its surface variants; specifically: resolve `norm_key = decode([t]).strip().casefold()` -> `max_u[norm_key] = max(...)` and retain each posting ID sharing that token text/normalized form if present in archive, OR keep best unique normalized terms up to `max_terms` — document clearly and retain full posting ID mapping so leading-space `" Fox"` and `"Fox"` variants both hit postings!).
  - Filter out: prompt wrappers, non-content / stopwords, digits & scientific notation (`is_informative_content_term`), and original query terms (casefolded normalized word set).
  - Keep top `max_terms=24` positive novel cues (stable tie-break by ascending `token_id`).
  - Normalized weights: `w(t) = u(t) / max_retained_u`.
  - Return `(weighted_terms, raw_u_dict)`.
- `select_mediator_first_tokens(per_probe_u: Tensor, *, tokenizer, query_words: AbstractSet[str], k_per_prompt: int = 2, wrapper_token_ids: AbstractSet[int] = frozenset()) -> list[list[tuple[int, float]]]`:
  - **NO archive filter!** Selects the top `k_per_prompt=2` highest positive novel first tokens per prompt before archive filtering (allowing mediators absent from the archive).
- **E2 two-step expansion**:
  - For each of the (up to 2 × 2 = **4**) `(probe_idx, first_token_id, u1_val)`:
    - Continuation prompt: `ASSOC_PROMPTS[probe_idx].format(question=question) + first_tok_str`
    - Matched neutral prompt conditioned on the same first token: `NULL_PROMPTS[probe_idx] + first_tok_str`
    - Batch **all 4** actual + 4 neutral continuations cleanly (using `use_cache=False`, `logits_to_keep=1`, left-padding identical to W4!).
    - Compute full-vocab lift `u2` for the next token.
    - Keep up to **4** informative positive novel second terms per prefix (filtered by `archive_token_ids`, `is_informative_content_term`, excluding `query_words`).
    - Geometric mean weight: `sqrt(norm_u1 * norm_u2)` where `norm_u1 = u1 / max_u1` (over selected mediators across prompts) and `norm_u2 = u2 / max_u2` (over positive novel second terms for that prefix, or across step 2).
    - Also track consecutive two-token phrase candidates `[(first_tok_id, second_tok_id, weight)]` with helper `filter_visible_phrases(phrases, check_adjacent_fn)` so two-token phrases are permitted ONLY if consecutive within a visible run!
  - Merge E2 candidates by `max` weight with E1 (`w_e1`), re-normalize if needed (keep `max(merged_weights)` as denominator in scoring), and cap at **32** terms!
- `score_combined_sparse(lex_scores: Mapping[int, float], exp_scores: Mapping[int, float], *, eligible_pages: Sequence[int], strong: bool, weak_lex_weight: float = 0.15, pool_k: int = 64, top_k: int = 16) -> tuple[list[int], list[int], dict[str, Any]]`:
  - Strong branch: A3-only fast path (`lex_scores` positive pages sorted by `(-score, page)`).
  - Weak branch:
    - If `exp_scores` non-empty and `lex_scores` non-empty and `weak_lex_weight > 0`:
      `score(p) = exp_scores.get(p, 0.0) / max_e + weak_lex_weight * lex_scores.get(p, 0.0) / max_l`
    - If `exp_scores` non-empty and (`lex_scores` empty or `weak_lex_weight == 0`):
      `score(p) = exp_scores.get(p, 0.0) / max_e`
    - If `exp_scores` empty: fall back to positive `lex_scores` (or empty if none).
  - Retrieve best `pool_k=64`, then select `top_k=16`. Stable tiebreak = ascending `page_id`.
  - Report `pool_size`, `n_ties_at_16`, `branch` (`"strong_lex"`, `"weak_e2"`, `"weak_e2_no_lex"`, `"weak_fallback_lex"`, `"empty"`).
- **S8 derangement & df-matched random cue sensitivity**:
  - `build_pre_filter_derangement(items_families: Sequence[str], *, seed: int = 611) -> tuple[list[int], dict[str, Any]]`:
    - Deterministic derangement mapping each item `i` to another item `j != i` from a **different** semantic family whenever possible (use backtracking/greedy swap seeded by `seed`; if a family has > `n/2` items, swap across families as much as possible and report `same_family_shortage` honestly — never drop an item!).
  - `sample_df_matched_random_cues(source_terms: Sequence[tuple[int, float]], term_df: Mapping[int, int], num_pages: int, *, excluded_tokens: AbstractSet[int], seed: int = 611) -> tuple[list[tuple[int, float]], dict[str, Any]]`:
    - Samples same-count random archive tokens matching log-df bins of `source_terms` (preserving each weight magnitude). Reports exact `shortage_count` if any df bin lacks enough eligible tokens (never drops an item silently!).
- `@dataclass(frozen=True) class W5ExpansionOutput`:
  - `e1_terms: list[tuple[int, float]]` (<=24 normalized)
  - `e2_terms: list[tuple[int, float]]` (<=32 normalized, merged by max with E1)
  - `e1_raw_u: dict[int, float]`
  - `e2_phrases: list[tuple[int, int, float]]`
  - `mediators: list[dict[str, Any]]`
  - `actual_probe_logits: Tensor | None` (optional on CPU for S8 pre-filter derangement; freeable when done)
  - `null_cache_bytes: int`
  - `expand_e1_ms: float`
  - `expand_e2_ms: float`
  - `total_expand_ms: float`
- `Wave5AssociativeExpander`:
  - Works with real HF Qwen models AND lightweight mock/tiny causal LMs in tests.
  - Methods:
    - `get_null_logits(model_id, tokenizer_digest, dtype_str) -> Tensor` (`[2, vocab]`, cached once in `NullLogitCache`).
    - `expand_item_e1(question, archive_token_ids, *, query_words, keep_logits=False) -> W5ExpansionOutput`
    - `expand_item_e2(question, archive_token_ids, *, query_words, e1_out=None, keep_logits=False, check_phrase_visible=None) -> W5ExpansionOutput`
    - `expand_from_raw_logits(actual_logits, null_logits, archive_token_ids, *, query_words, max_terms=24)` (for S8 pre-filter derangement replay on receiving archive!).

### Verification Tests (`tests/v4/w5/test_w5_expand_gate.py`)
Write thorough unit tests covering:
1. `colocation_gate`: co-located 2-word hit passes (`c1>=2, p<=2/32`), scattered/non-colocated hits fail, single-word multi-subword hit yields `c1=1` (fails!), empty postings return `empty=True, strong=False`, deterministic across runs, sparse runtime doesn't scale with empty pages.
2. `max_idf_gate`: matches `df / N <= 0.01` rule exactly.
3. `compute_full_vocab_lift`: matches exact hand-computed `sqrt(p/max_p) * clip(log p - log p0, 0, 8)` formula, proves rare-rank-beyond-256 high-lift archive token IS captured (fixing W4's top-256 pre-truncation bug!).
4. `select_e1_terms` caps at 24, filters digits/stopwords/query terms, resolves leading-space/case variants, normalizes max weight to `1.0`.
5. `expand_item_e2` picks 2 mediators/prompt BEFORE archive filter, batches 4 continuations with conditioned neutral prompts, computes geometric mean weight, merges by max with E1, caps at 32.
6. `score_combined_sparse`: strong skips expansion, weak uses `E/max + 0.15*L/max`, `S9` omits lexical term (`weak_lex_weight=0.0`), empty E falls back to L, tiebreak by ascending page ID.
7. `build_pre_filter_derangement` produces zero self-maps and zero same-family maps on balanced 5-family input, reports shortage cleanly on unbalanced input; `sample_df_matched_random_cues` preserves count/weights and reports shortages.
8. `NullLogitCache` caches across items and reports `cache_bytes > 0` without recomputing nulls.

Run: `pytest tests/v4/w5/test_w5_expand_gate.py -q` and confirm all pass before finishing.
Do NOT commit or push.
