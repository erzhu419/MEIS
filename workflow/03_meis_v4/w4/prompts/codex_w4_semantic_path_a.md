# Codex Harness Prompt — Wave 4 Worker 3: Compact Semantic Index, Shortlist MaxSim & Path A Runner

Respond strictly in **English**.

## Goal
Implement:
1. `hegelkv/v4/w4/semantic.py`: frozen compact semantic page encoder (`CompactSemanticIndex` for `BAAI/bge-small-en-v1.5`, `local_files_only=True`, optional `±16` visible-token halo, FP16/BF16/FP32) AND shortlist-only contextual MaxSim reranker (`ShortlistMaxSimReranker` using frozen Qwen layers 1–2 with local positions).
2. `hegelkv/v4/w4/run_path_a.py`: CLI runner implementing all Path A retrieval + reader arms (`A0..A9`, `A4_shuf`, `A5_shuf`, `A4_no_halo`, `legacy_snapkv`, `legacy_quest_hiertree`) across NoLiMa (`dev_w3`, `fresh_confirm`, `stress_64k`) and LongMemEval-KU (`fixed_pack`, `oldest_first`, `newest_complete_chronological`, `full_authorized_history`) with reader layout `{Gsafe, C}`.
3. `tests/v4/w4/test_w4_semantic_path_a.py`: CPU-only unit & tiny integration tests.

Reference specification: `workflow/03_meis_v4/w3/attachments/MEIS_v4_Wave4_dispatch.md` (Section "A • Retrieval").

## Strict File Whitelist (DO NOT modify anything else!)
Create ONLY:
1. `hegelkv/v4/w4/semantic.py`
2. `hegelkv/v4/w4/run_path_a.py`
3. `tests/v4/w4/test_w4_semantic_path_a.py`

**FORBIDDEN**: Do NOT touch `hegelkv/v4/w4/{contracts,postings,expansion}.py`, `hegelkv/v4/w3/`, `remapkv/`, `paper*/`, `phase*/`, or any frozen file. Note Workers 2 and 3 run in parallel — import `hegelkv.v4.w4.postings` and `hegelkv.v4.w4.expansion` cleanly inside `run_path_a.py` (following the exact interface defined below: `SparsePostingStore.build(...)`, `.route_idf(...)`, `.route_bm25(...)`, `.score_lexical(...)`, `.score_bm25(...)`, `.rank_rrf(...)`, `zero_safe_bm25_rrf(...)`, `QueryAssociativeExpander(...)`).

## Exact Requirements

### 1. `hegelkv/v4/w4/semantic.py`
- `BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "`
- `CompactSemanticIndex`:
  - Loads `AutoTokenizer.from_pretrained(model_path, local_files_only=True)` + `AutoModel.from_pretrained(model_path, local_files_only=True)` (frozen `eval().requires_grad_(False)`), OR accepts injected `(model, tokenizer)` for fast CPU unit tests.
  - Encodes each 64-token reader page independently with optional `halo_tokens: int = 16` visible tokens on each side. **Critical causal/visibility guard**: a halo MUST NEVER cross a `visible_spans` boundary or include excluded/invisible tokens! Score is assigned strictly to the center page ID (never credit unread halo tokens in recall evaluation).
  - Normalized CLS pooling (`F.normalize(last_hidden_state[:, 0], dim=-1)`), stored in compact `dtype` (`fp16` default on CUDA / `fp32` on CPU). Records exact `dense_index_bytes` (`page_vecs.numel() * page_vecs.element_size()`), `ingest_ms`, `num_pages`, `retokenization_count`, and `encoder_digest`.
  - `score_query(query_text: str, *, eligible_pages: Sequence[int], instruction: str = BGE_QUERY_INSTRUCTION, strip_wrappers_suite: str | None = None) -> tuple[list[tuple[int, float]], float]` (returns ranked `(page_id, cosine)` descending with ascending `page_id` tie-break + `route_ms`).
  - `encode_queries_batch(query_texts: Sequence[str], ...) -> Tensor` for efficient batched scoring and the `shuffled_query` negative control (deterministic derangement across items!).
  - Supports `build_rrf_and_split_proposals(bm25_ranked, dense_ranked, *, pool_k=64, top_k=16)`:
    - Computes top-64 dense, top-64 BM25, their equal-RRF (`1/(60+r)`) union truncated to 64 (`proposals_64`).
    - Pure dense top-K (`A4`), equal RRF top-K (`A5`), and diversity-preserving `8 distinct lexical + 8 distinct dense` (`A6` — scans beyond duplicates in dense so exact `top_k` distinct pages are returned when available!).
- `ShortlistMaxSimReranker`:
  - Takes a frozen Qwen causal LM (or injected tiny test module) and runs ONLY layers `0..num_layers-1` (`num_layers=2` default) with **independent local positions `0..len-1`** on each of the `<= 64` candidate center pages (NO halo!) and on the query tokens.
  - Computes cosine MaxSim summed over content query tokens with capped IDF weights (`min(idf_t, idf_cap)`): `sum_i w_i * max_j cos(h_i, h_j)`.
  - Reranks the shortlist via equal RRF of `proposal_rank` and `maxsim_rank`, returning top-`16` plus diagnostics (`pages_inspected`, `rerank_ms`, `h2d_bytes`, `candidate_order_shuffle_control`, `query_shuffle_control`).

### 2. `hegelkv/v4/w4/run_path_a.py`
CLI flags:
- `--stage {screen_dev,confirm_fresh,ku_policies,transfer_3b}` (required)
- `--suite {nolima,longmemeval_ku}` (default `nolima`)
- `--data-dir Path`
- `--model-path Path` (Qwen2.5-1.5B or 3B, or `tiny` for CPU smoke test)
- `--bge-path Path` (local `bge-small-en-v1.5`, optional if running sparse-only arms)
- `--eval-lens INT` (default `16384`; supports `65536` for NoLiMa stress / KU)
- `--n-items INT` (default `100` for NoLiMa, `0` = all 78 for KU)
- `--ku-policy {fixed_pack,oldest_first,newest_complete_chronological,full_authorized_history}` (default `fixed_pack`)
- `--reader-layout {Gsafe,C}` (default `Gsafe`)
- `--arms ...` (subset of `A0_random`, `A1_lexical`, `A2_idf`, `A3_bm25`, `A4_bge`, `A4_bge_nohalo`, `A4_bge_shuf`, `A5_bm25_bge_rrf`, `A5_bge_shuf`, `A6_8lex_8bge`, `A7_assoc_expand`, `A8_assoc_shuf`, `A9_shortlist_maxsim`, `A9_order_shuf`, `A9_query_shuf`, `legacy_snapkv`, `legacy_quest_hiertree`)
- `--top-k 16`, `--pool-k 64`, `--halo 16`, `--seed 42`, `--dtype bf16|fp16|fp32`, `--device auto|cuda|cpu`, `--output-json Path`, `--dry-run`, `--skip-reader` (retrieval-only fast screen!).
- Computes exact retrieval metrics strictly on **delivered final survivor pages** (never crediting unread halo!): `any_page_hit@16`, `full_needle_coverage@16`, `hit@64`, `mrr`, `random_null_by_item`; for KU: `ans_substr`, `ans_substr_num`, `token_f1`, `latest_rec`, `all_evid_rec`, `evidence_cohort` (`complete`/`partial`/`absent`); for NoLiMa: `contains_ci`, `em_ci`, `acc_given_full`, `acc_given_incomplete`.
- Always validates outputs via `assert_finite_json` before writing `--output-json`. Note: when `--stage confirm_fresh`, uses `load_nolima_w4_panel(..., split="fresh_confirm")` and records `split_kind` (`placement_replication` if families overlap) verbatim in output JSON!
- On `--dry-run`, prints full JSON execution plan and exits 0 without loading model weights.

### 3. `tests/v4/w4/test_w4_semantic_path_a.py`
Test:
- Halo visibility clamping (halo NEVER crosses `visible_spans` or reads excluded page tokens).
- `A6` `8 lex + 8 dense` exact deduplication and scanning beyond duplicates.
- `A4_shuf` / `A5_shuf` derangement differs from identity (`n >= 2`).
- `ShortlistMaxSimReranker` independent local positions, capped-IDF MaxSim, `pages_inspected <= 64`, and deterministic tie-breaking.
- `run_path_a.py --dry-run` works cleanly and validates JSON schema.
- Tiny mock end-to-end retrieval metrics strictly exclude unread halo coverage.

## Verification
Run: `pytest -q tests/v4/w4/test_w4_semantic_path_a.py`
Check `git status --short` (ONLY the 3 whitelisted files).
