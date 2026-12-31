You are Codex (`gpt-6.3-astra @ ultra`) implementing **MEIS v4 Wave 5 — Worker A1 (`contracts` & `postings`)**.
Respond in concise **English**.

### Repository & Worktree
- Working directory: `/home/erzhu419/mine_code/MEIS/.meis_v4_wt`
- Base commit: `4bf76e5` (branch `meis-v4-deep-exploration`)
- Read-only references you may inspect (DO NOT MODIFY):
  - `workflow/03_meis_v4/w4/attachments/MEIS_v4_Wave5_dispatch.md` (Sections 0, 1, 2, 4)
  - `hegelkv/v4/w4/contracts.py`
  - `hegelkv/v4/w4/postings.py`

### Strict File Whitelist (ONLY create/edit these files)
1. `hegelkv/v4/w5/__init__.py`
2. `hegelkv/v4/w5/contracts.py`
3. `hegelkv/v4/w5/postings.py`
4. `tests/v4/w5/test_w5_postings.py`

### Hard Boundaries
- **DO NOT** modify anything outside the whitelist (zero edits to `hegelkv/v4/w3/`, `hegelkv/v4/w4/`, `remapkv/`, `paper*/`, `workflow/03_meis_v4/w4/`).
- Keep `hegelkv/v4/w5/__init__.py` minimal (module docstring + constants only; NO eager imports of `gate`, `expand`, `binding`, `panels`, or runners, because sibling workers create those concurrently).
- **No silent fallback**: ambiguous/revoked/missing/conflicting/unauthorized dispatch decisions MUST return typed abstention (never silently pick the first entry).
- **No forbidden selector inputs**: suite names, split metadata, gold values, offsets, directive locations, item identifiers, or label-derived gates may never enter a selector.

### Exact Requirements

#### 1. `hegelkv/v4/w5/contracts.py`
- Export locked Wave 5 constants:
  - `DEV_SEED = 601`, `CONFIRM_SEED = 611`
  - `PAGE_SIZE = 64`, `SINK_TOKENS = 64`, `LOCAL_WINDOW = 512`
  - `W5_SUPPORTED_LAYOUTS = ("Gsafe", "D")`
  - `ABSTENTION_STATUSES = frozenset({"ambiguous", "revoked", "missing", "conflicting", "unauthorized", "unlinked"})`
  - `BOOTSTRAP_RESAMPLES = 10000`
- Re-export W4 contract utilities directly from `hegelkv.v4.w4.contracts`:
  - `W4ByteAccounting`, `W4TimingStats`, `W4TraceRecord`, `assert_finite_json`, `assert_paired_geometry_inputs`, `file_or_dir_digest`, `gpu_identity`, `normalize_r6_payloads`, `paired_route_hash_rope_independent`, `prompt_hash`, `resolve_gsafe_cap`, `software_ref`, `strip_prompt_wrappers`, `survivor_hash`.
- Add `TypedDispatchDecision` (frozen dataclass):
  - `modality: str` (`"structured_record"` or `"ordinary_text"`)
  - `status: str` (`"active"`, or one of `ABSTENTION_STATUSES`, or `"fallback_redacted"`)
  - `selected_pages: tuple[int, ...]`
  - `abstained: bool`
  - `reason: str = ""`
  - `fallback_used: bool = False`
  - `fallback_cost_bytes: int = 0`
- Add `validate_dispatch_decision(decision: TypedDispatchDecision, *, allow_redacted_fallback: bool = False) -> None`:
  - For `modality == "structured_record"`:
    - If `status == "active"`, require `not abstained`, `len(selected_pages) == 1`, `not fallback_used`.
    - If `status in ABSTENTION_STATUSES`, require `abstained == True`, `len(selected_pages) == 0`, `not fallback_used`.
    - If `status == "fallback_redacted"`, require `allow_redacted_fallback == True`, `fallback_used == True`, `fallback_cost_bytes >= 0`.
  - Reject unknown modality or status.
- Add `validate_public_selector_inputs(params: Mapping[str, Any]) -> None`:
  - Fail closed (`ValueError`) if any key is in forbidden selector keys:
    `suite`, `split`, `split_kind`, `gold`, `gold_answers`, `gold_ids`, `gold_page`, `offsets`, `needle_span`, `directive_page`, `directive_start`, `directive_end`, `item_index`, `test_id`, `exp_id`, `label`, `answer`, `answer_ids`, `stale`, `stale_page`, `gold_position`, `stale_position`.
  - (Note: wrapper-stripping helper accepts a public archive schema modality, NOT suite names in selector scoring.)
- Add Wave 5 check helpers:
  - `validate_no_duplicate_reads(physical_read_ids: Sequence[int]) -> None`
  - `validate_chronological_reads(physical_read_ids: Sequence[int]) -> None`
  - `validate_eligible_reads(physical_read_ids: Sequence[int], eligible_pages: Sequence[int]) -> None`
  - `validate_no_hidden_page_access(physical_read_ids: Sequence[int], visible_token_spans: Sequence[tuple[int, int]], page_size: int = 64) -> None`
  - `validate_group_identity(rows: Sequence[Mapping[str, Any]], keys: Sequence[str]) -> None`
  - `validate_archive_version(expected: str, actual: str) -> None`
  - `validate_detached_scoring(selector_record: Mapping[str, Any]) -> None` (ensures no gold/answer fields leaked into route records).
- Add statistical helpers (pure stdlib, deterministic, finite):
  - `paired_bootstrap_ci(diffs: Sequence[float], *, n_resamples: int = 10000, seed: int = 611, alpha: float = 0.05) -> dict[str, float]` returning `mean`, `lo`, `hi`, `n`, `seed`, `n_resamples`.
  - `cluster_bootstrap_ci(clusters: Mapping[Any, Sequence[float]], *, n_resamples: int = 10000, seed: int = 611, alpha: float = 0.05) -> dict[str, float]` (resamples cluster keys with replacement; computes ratio-of-sums / equal-item mean over resampled clusters).
  - `exact_mcnemar_two_sided(b: int, c: int) -> float` (exact binomial two-sided p-value for discordant counts `b, c`).
  - `holm_adjust(p_values: Sequence[float]) -> list[float]` (step-down Holm-Bonferroni adjusted p-values clipped to `[0, 1]`).
  - `wilson_interval(k: int, n: int, *, z: float = 1.959963984540054) -> tuple[float, float]` and `exact_clopper_pearson_interval(k: int, n: int, *, alpha: float = 0.05) -> tuple[float, float]` (exact binomial interval using `scipy.stats.beta` if available, else deterministic pure-Python bisection with `math.lgamma` / regularized incomplete beta).

#### 2. `hegelkv/v4/w5/postings.py`
- Reuse `hegelkv.v4.w4.postings.{SparsePostingStore, _is_content_term, _without_wrappers, _public_runs, _rrf_scores, rank_rrf, zero_safe_bm25_rrf}` without changing W4.
- Implement `Wave5PostingStore(SparsePostingStore)` preserving `A2` (`route_idf`, `score_idf`) and `A3` (`score_bm25`, `route_bm25`) EXACTLY:
  - `score_positive_idf(query_ids, *, eligible_pages)` -> sorted `(page, score)` strictly for `score > 0.0`.
  - `score_positive_bm25(query_ids, *, eligible_pages, k1=1.2, b=0.75, content_only=True, tokenizer=None)` -> sorted `(page, score)` strictly for `score > 0.0`.
  - **S1 content-matched IDF**: `score_content_idf(query_ids, *, eligible_pages, tokenizer, positive_only=True)` and `route_content_idf(query_ids, *, eligible_pages, tokenizer, top_k=16)` — applies the EXACT same wrapper stripping and `_is_content_term` normalization as `A3`, using the same IDF formula `1 + log((1 + N) / (1 + df))` normalized to `[0, 1]` via FP32 (matching A2's scale) or unnormalized positive sum (document clearly; store both raw positive scores and sorted ranks). Wait: match A2's formula (`1 + log((1 + N) / (1 + df))` divided by sum over distinct content query terms) so S1 vs S0 isolates wrapper/content matching cleanly!
  - **Separate neutral padding**: `pad_eligible_neutral(selected_pages: Sequence[int], eligible_pages: Sequence[int], target_k: int, *, seed: int, item_key: str) -> tuple[list[int], list[int]]`:
    - Deduplicates `selected_pages` preserving order, keeps only eligible pages, caps at `target_k`.
    - Fills remaining slots (if any) from `sorted(set(eligible_pages) - set(selected))` using a deterministic SHA-256 seeded permutation keyed by `(seed, item_key)` — completely independent of evidence scores!
    - Returns `(final_pages, neutral_padding_pages)` so callers report `top-k before padding` and `physical recall after padding`, giving zero score credit to padding.
  - **Sparse term contributions for `gate.py`**:
    - `term_page_contributions(query_ids, *, eligible_pages, k1=1.2, b=0.75, content_only=True, tokenizer=None) -> tuple[dict[str, dict[int, float]], dict[str, int]]`:
      - Groups query tokens into normalized non-stopword word units (when `tokenizer` is provided, decode query tokens preserving word boundaries / leading whitespace so multi-subword words map to a single normalized word key; fall back to `str(token)` if no tokenizer).
      - Returns `(word_to_page_contrib, word_to_df)` containing ONLY positive BM25 contributions over eligible pages!
  - **Weighted expansion BM25 for `E1`/`E2`**:
    - `score_weighted_terms_bm25(term_weights: Mapping[int, float], *, eligible_pages, k1=1.2, b=0.75, positive_only=True) -> list[tuple[int, float]]`:
      - For each `(token, weight)` with `weight > 0` and `token` in `self.df`: computes BM25 contribution `weight * idf * tf * (k1 + 1) / (tf + norm)` over eligible pages only. Returns sorted `(page, score)` with `score > 0.0` (if `positive_only`).
  - **Tie diagnostic**: `count_cutoff_ties(scored_pages: Sequence[tuple[int, float]], top_k: int) -> int`: counts how many pages share the score of the `top_k`-th item beyond `top_k` (0 if fewer than `top_k` items or empty).
  - **Optional phrase-adjacency helper**: `has_consecutive_phrase(token_pair: tuple[int, int], page_ids: Sequence[int]) -> bool` or token-pair posting check helper if raw IDs are given outside store.
- Implement `CorpusPageBM25Store` for BRIGHT external transfer (CPU streaming, NO per-query full-index Python sort!):
  - Class method `from_documents(doc_ids: Sequence[str], doc_token_ids: Sequence[Sequence[int]], *, page_size: int = 64, k1: float = 1.2, b: float = 0.75) -> CorpusPageBM25Store`:
    - Breaks each document **separately** into `page_size`-token windows (never mixing two documents in one page!).
    - Stores `page_to_doc: list[int]`, `doc_ids: tuple[str, ...]` (opaque string IDs), page-level inverted postings (`dict[int, tuple[array, array]]` or CSR arrays `offsets/pages/tfs` over `int32`), page lengths, `avg_page_len`, AND **document-level** inverted postings, document lengths, `avg_doc_len` (so ordinary document BM25 is computed cleanly on the exact same tokenization & normalization!).
    - Records `build_ms` and `posting_bytes` (exact packed array bytes for page index and doc index separately).
  - `score_pages_sparse(term_weights: Mapping[int, float], *, k1: float | None = None, b: float | None = None) -> dict[int, float]`:
    - Sparse touched-page accumulator returning ONLY `{page_idx: score}` with `score > 0.0`.
  - `rank_docs_from_pages(page_scores: Mapping[int, float], *, excluded_ids: AbstractSet[str] = frozenset(), top_k: int | None = None) -> list[tuple[str, float]]`:
    - Aggregates `doc_score = max(page_scores[p] for p in doc_pages if p in page_scores)`.
    - Excludes `excluded_ids`.
    - Sorts by `(-score, opaque_doc_id)` strictly!
    - Also accepts `top_k` using `heapq.nsmallest` when `top_k is not None` and much smaller than `len(scores)` so NO full-index sort is performed per query!
  - `rank_docs_bm25(query_term_weights: Mapping[int, float], *, excluded_ids: AbstractSet[str] = frozenset(), top_k: int | None = None, k1: float | None = None, b: float | None = None) -> list[tuple[str, float]]`:
    - Ordinary document-level BM25 using sparse touched-doc accumulator and `(-score, opaque_doc_id)` tie-break.

### Verification Tests (`tests/v4/w5/test_w5_postings.py`)
Write thorough unit tests covering:
1. `TypedDispatchDecision` rejects ambiguous/revoked/missing/conflicting/unauthorized silently picking a page; accepts abstention & authorized fallback with cost.
2. `validate_public_selector_inputs` rejects forbidden keys (`suite`, `gold_page`, `directive_page`, `item_index`, etc.).
3. Statistical helpers (`paired_bootstrap_ci`, `cluster_bootstrap_ci`, `exact_mcnemar_two_sided`, `holm_adjust`, `exact_clopper_pearson_interval`) match known closed-form values and are deterministic.
4. `Wave5PostingStore` gives **exact parity** with W4 `SparsePostingStore` on `route_idf` (`A2`) and `route_bm25` (`A3`), while `S1` strips wrappers/stopwords cleanly.
5. `score_positive_bm25` and `score_positive_idf` never emit zero scores; `pad_eligible_neutral` is deterministic, evidence-independent, and separates neutral padding from scored hits.
6. `term_page_contributions` groups multi-subword words once and returns only positive eligible contributions.
7. `score_weighted_terms_bm25` scales BM25 contributions linearly with term weights and ignores non-positive weights.
8. `CorpusPageBM25Store` never mixes documents across page boundaries, uses max-page aggregation with opaque-ID tiebreaks, respects `excluded_ids`, matches brute-force BM25 scores to `<1e-12`, and separates doc-BM25 from page-BM25.

Run: `pytest tests/v4/w5/test_w5_postings.py -q` and confirm all pass before finishing.
Do NOT commit or push.
