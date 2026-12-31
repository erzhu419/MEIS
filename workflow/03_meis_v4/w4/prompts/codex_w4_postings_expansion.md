# Codex Harness Prompt — Wave 4 Worker 2: Sparse Postings & Query Associative Expansion

Respond strictly in **English**.

## Goal
Implement:
1. `hegelkv/v4/w4/postings.py`: true sparse inverted index (`SparsePostingStore`) with zero dense vector allocations, exact ingest-time `df` and term frequencies, `score_idf`, `score_bm25(k1=1.2, b=0.75)`, and exact parity with `hegelkv/v4/w3/scout.py`'s `route_idf_lexical`.
2. `hegelkv/v4/w4/expansion.py`: query-only associative expansion (`QueryAssociativeExpander`) using two frozen Qwen association prompts + matching null prompts, keeping top-12 positive non-numeric content terms present in archive postings, fused via equal RRF with original BM25, plus deterministic derangement negative control.
3. `tests/v4/w4/test_w4_postings_expansion.py`: comprehensive CPU unit tests.

Reference specification: `workflow/03_meis_v4/w3/attachments/MEIS_v4_Wave4_dispatch.md` (Section "A • Retrieval", items 1–2) and `hegelkv/v4/w4/contracts.py`.

## Strict File Whitelist (DO NOT modify anything else!)
Create ONLY:
1. `hegelkv/v4/w4/postings.py`
2. `hegelkv/v4/w4/expansion.py`
3. `tests/v4/w4/test_w4_postings_expansion.py`

**FORBIDDEN**: Do NOT touch `hegelkv/v4/w4/contracts.py`, `hegelkv/v4/w3/`, `remapkv/`, `paper*/`, `phase*/`, or any frozen file.

## Exact Requirements

### 1. `hegelkv/v4/w4/postings.py`
- `SparsePostingStore`:
  - `build(token_ids: Sequence[int], *, page_size: int = 64, visible_spans=None, tokenizer=None, strip_wrappers: bool = False, suite: str | None = None, mask_r6_payloads: bool = False) -> SparsePostingStore`
  - **Public-only enforcement**: when `visible_spans` is provided, tokens outside `visible_spans` MUST be zeroed/omitted BEFORE indexing (never enter postings, offsets, `df`, or `tf`). When `mask_r6_payloads=True`, call `normalize_r6_payloads` from `hegelkv.v4.w4.contracts` before indexing (requires `tokenizer`).
  - Data layout (ZERO dense page vectors allocated!):
    - `offsets: dict[int, tuple[int, int]]` (or compact sorted token->offset array/CSR)
    - `posting_pages: list[int]` / `array('I')` or `torch.int32` 1D tensor of sorted unique page IDs per token (ONLY nonempty postings stored!)
    - `posting_tfs: ...` (1D `int32` term frequency aligned with `posting_pages`)
    - `df: dict[int, int]` / aligned `int32` tensor computed at ingest time (NOT recomputed at query time!)
    - `page_lengths: list[int]` (number of indexed tokens per page) and `avg_page_len: float`
    - `num_pages: int`, `page_size: int`, `ingest_ms: float`
  - `posting_bytes` property: exact byte count of nonempty postings + offsets + df + page_lengths + tf arrays (no hidden dense tensor!).
  - `score_idf(query_ids: Sequence[int], *, eligible_pages: Sequence[int]) -> list[tuple[int, float]]`:
    - Uses exact real-valued IDF formula matching `hegelkv/v4/w3/scout.py`'s `idf_lexical_scores` / `route_idf_lexical`: `1 + log((1 + num_pages) / (1 + df[t]))`, scoring unique query tokens present in each page (`sum(w[t] for t in unique_q & unique_page)`), descending score with ascending `page_id` tie-break.
    - Query-time work touches ONLY postings for present query terms!
  - `route_idf(query_ids, *, eligible_pages, top_k=16) -> tuple[list[int], dict[str, Any]]`: returns top-K page IDs + timing/byte/score diagnostics.
  - `score_lexical(query_ids, *, eligible_pages) -> ...` (W3 unweighted unique overlap parity).
  - `score_bm25(query_ids, *, eligible_pages, k1: float = 1.2, b: float = 0.75, content_only: bool = False, tokenizer=None) -> list[tuple[int, float]]`:
    - Standard Okapi BM25 over sparse postings with IDF `log(1 + (N - df + 0.5) / (df + 0.5))` (strictly non-negative for all `df <= N`), `tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))`.
    - When `content_only=True` and `tokenizer` is provided, filter stopwords/punctuation/wrappers from query tokens (keep substantive content tokens only, fallback to unfiltered if empty).
    - Exact ascending `page_id` tie-break.
  - `route_bm25(query_ids, *, eligible_pages, top_k=16, k1=1.2, b=0.75, content_only=False, tokenizer=None) -> tuple[list[int], dict[str, Any]]`.
  - `rank_rrf(rankings: Sequence[Sequence[int]], *, weights: Sequence[float] | None = None, rrf_k: int = 60, top_k: int = 16, eligible_pages: Sequence[int] | None = None) -> list[int]`:
    - Equal-weight (or weighted) RRF `sum(w / (rrf_k + r))` with 1-indexed rank `r` and deterministic ascending `page_id` tie-break. Also export `zero_safe_bm25_rrf(...)` where a zero-score page in a ranking contributes `0.0` instead of `1/(60+r)`.

### 2. `hegelkv/v4/w4/expansion.py`
- Default prompt templates (English, generic, ZERO benchmark answer vocabulary or needle annotations):
  - `ASSOC_PROMPTS`: two short prompts asking for (a) associated concrete objects/entities and (b) associated locations/settings implied by `{question}` (no reader prompt modification!).
  - `NULL_PROMPTS`: identically normalized templates with `{question}` removed.
- `is_informative_content_term(token_text: str) -> bool`: rejects empty, whitespace-only, pure punctuation, pure digits/numeric tokens, single-char non-word tokens, and common English stopwords.
- `select_expanded_terms(actual_logits: Tensor, null_logits: Tensor, *, tokenizer, archive_token_ids: AbstractSet[int], top_candidates: int = 256, max_terms: int = 12) -> list[tuple[int, float]]`:
  - Uses first next-token `log_softmax` logits across the 2 actual prompts vs 2 matching null prompts (`score = log p(t|q) - log p(t|null)`).
  - Examines top-`256` candidates per actual prompt, keeps strictly positive-scoring non-numeric informative content terms that exist in `archive_token_ids` (present in public archive postings), deduplicates keeping max score, returns top `max_terms` (`12`) sorted by descending score (deterministic token_id tie-break).
- `derangement_indices(n: int, seed: int = 42) -> list[int]`: deterministic fixed derangement (`perm[i] != i` for all `i` when `n >= 2`; raises or handles `n == 1`).
- `QueryAssociativeExpander`:
  - `__init__(self, model=None, tokenizer=None, *, device="cpu", top_candidates=256, max_terms=12)`
  - `expand_batch(self, questions: Sequence[str], archive_token_ids_per_item: Sequence[AbstractSet[int]]) -> list[ExpansionResult]` (batches the 2 actual + 2 null prompts through frozen `model` under `torch.inference_mode()`, records exact `expand_ms` and expanded term IDs/scores).
  - `route_with_expansion(self, store: SparsePostingStore, query_ids: Sequence[int], expanded_terms: Sequence[tuple[int, float]], *, eligible_pages: Sequence[int], top_k: int = 16, rrf_k: int = 60, mode: str = "rrf") -> tuple[list[int], dict[str, Any]]`:
    - `mode="orig_only"`: BM25 over original query.
    - `mode="expansion_only"`: BM25 over expanded terms (zero score contributes `0.0`).
    - `mode="rrf"`: equal-weight RRF fusing original BM25 (zero-safe) + expansion-only BM25 (zero-safe).
  - Also exposes `build_shuffled_expansions(expansions, seed=42)` for Arm `A8`.

### 3. `tests/v4/w4/test_w4_postings_expansion.py`
Test:
- **100% exact parity** between `SparsePostingStore.route_idf` and `hegelkv.v4.w3.scout.ScoutIndex.route_idf_lexical` across multiple random token archives, eligible subsets, and ties!
- Zero dense allocations verified (`posting_bytes` matches actual nonempty postings; `df` matches ingest-time counts).
- Visibility span isolation (excluded pages never appear in postings or `df`).
- BM25 scoring & `content_only=True` filtering & `zero_safe_bm25_rrf` (zero-score contributes `0.0`).
- `select_expanded_terms` (positive-only, non-numeric, present-in-archive, top-12 cap, tie-break), `derangement_indices` (`perm[i] != i`), and `QueryAssociativeExpander` with a tiny mock causal LM returning deterministic logits.

## Verification
Run: `pytest -q tests/v4/w4/test_w4_postings_expansion.py`
Check `git status --short` (ONLY the 3 whitelisted files).
