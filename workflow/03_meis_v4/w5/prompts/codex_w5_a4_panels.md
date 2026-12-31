You are Codex (`gpt-6.3-astra @ ultra`) implementing **MEIS v4 Wave 5 — Worker A4 (`panels`)**.
Respond in concise **English**.

### Repository & Worktree
- Working directory: `/home/erzhu419/mine_code/MEIS/.meis_v4_wt`
- Base commit: `4bf76e5` (branch `meis-v4-deep-exploration`)
- Read-only references you may inspect (DO NOT MODIFY):
  - `workflow/03_meis_v4/w4/attachments/MEIS_v4_Wave5_dispatch.md` (Sections 2, 4)
  - `hegelkv/v4/w4/contracts.py` (especially `_dev_placements`, `_fresh_placements`, `_render_nolima`, `load_nolima_w4_panel`, `load_ku_w4_items`)
  - `hegelkv/sota_bench/datasets.py`

### Strict File Whitelist (ONLY create/edit these files)
1. `hegelkv/v4/w5/panels.py`
2. `tests/v4/w5/test_w5_panels.py`

### Hard Boundaries
- **DO NOT** modify anything outside the whitelist (zero edits to `hegelkv/v4/w4/*`, `hegelkv/v4/w3/*`, `remapkv/`, or sibling W5 modules).
- **No benchmark-specific routing code** and **no gold/reasoning leakage** into public query objects (especially BRIGHT: separate public queries/docs from `gold_ids`!).

### Exact Requirements (`hegelkv/v4/w5/panels.py`)

#### 1. Fresh 200-Item NoLiMa 16K Placement Panel
- `load_nolima_w5_placement_panel(nolima_dir, tokenizer, *, seq_len=16384, n_items=200, seed=611, page_size=64, prompt_mode="chat", exclude_seeds=(1, 42, 511)) -> tuple[list[W4NoLiMaItem], dict[str, Any]]`:
  - Replays W4's `_dev_placements(cases, books, s)` for each `s in exclude_seeds` AND also replays W4's `fresh_confirm` placement selection (`_fresh_placements(..., seed=42, n_items=100)` and `seed=511` if distinct) so ALL prior W3/W4 placements are in the `excluded` set!
  - Draws `n_items=200` distinct placements **absent from all prior panels**, balanced over the 5 base families (`exp_id.removesuffix("Inv")`), inversion (`Inv` vs non-`Inv`), depths (`(0.10, 0.30, 0.50, 0.70, 0.90)`), and books.
  - If the 5-depth product cannot supply `n_items` unseen placements, fill ONLY via a predeclared unused finer depth grid `[(i + 0.5) / steps for i in range(steps)]` (disjoint from `_DEPTHS`).
  - Uses deterministic `rng = random.Random(seed)`.
  - Renders with W4's frozen `_render_nolima`.
  - Sets `split_kind = "placement_replication_w5"`.
  - Returns `(items, meta)` where `meta` includes:
    - `split_kind`: `"placement_replication_w5"`
    - `seed`: `seed`
    - `exclude_seeds`: `list(exclude_seeds)`
    - `excluded_count`: `len(excluded)`
    - `overlapping_placements`: `[]` (assert empty!)
    - `family_counts`, `inversion_counts`, `book_counts`, `depth_counts`
    - `used_finer_depth_grid`: `bool`
- `select_balanced_crossover_subset(items: Sequence[W4NoLiMaItem], n: int = 100) -> list[int]`:
  - Returns `n` indices balanced across base families & inversion for the 3B crossover (first 100 balanced prompts).
- `remap_pages_by_source_span(source_prefix_len: int, target_prefix_len: int, page_ids: Sequence[int], *, page_size: int = 64) -> list[int]`:
  - Helper to remap page IDs when comparing tokenizers by exact common source spans (proportional or exact span map via `remap_pages_exact_spans(source_offsets, target_offsets, page_ids, page_size=64)`). Provide `remap_pages_exact_spans`!

#### 2. Nested Page-Aligned 100-Case Halo Falsifier Panel
- `@dataclass(frozen=True) class HaloProbeCase`:
  - `case_id: str`
  - `base_index: int`
  - `seq_len: int` (`16384` or `65536`)
  - `alignment: str` (`"centered"` or `"split"`)
  - `exp_id: str`
  - `test_id: str`
  - `book_idx: int`
  - `normalized_depth: float`
  - `item: W4NoLiMaItem`
  - `needle_pages: tuple[int, ...]` (strictly length 1 for `"centered"`, strictly length 2 consecutive for `"split"`!)
  - `local_context_hash: str` (SHA-256 of the exact `±96` tokens surrounding the needle, proving 16K/64K match!)
- `load_halo_falsifier_panel(nolima_dir, tokenizer, *, n_cases=100, seed=611, page_size=64, prompt_mode="chat", local_pad=96, lengths=(16384, 65536)) -> tuple[list[HaloProbeCase], dict[str, Any]]`:
  - Selects `n_cases=100` balanced base cases (preferring needles whose token length fits comfortably inside a single 64-token page with margin, and skipping any needle > `page_size - 4` if any exist — report skipped count cleanly).
  - For each base case `(needle, query, book, depth)`:
    - Builds a **16K** base prefix with book slice aligned on exact `page_size=64` boundaries:
      - `centered`: places the needle cleanly centered inside ONE page `[p * 64, (p+1) * 64)` (`len(needle_pages) == 1`, non-zero left and right margin inside that page!).
      - `split`: shifts the needle start by an exact offset so the needle **straddles a 64-token page boundary** (`needle_pages == (p, p + 1)`, with at least 1 needle token in page `p` and at least 1 needle token in page `p + 1`!).
    - Extends `16K` -> `64K` by adding **exact multiples of 64 tokens** of extra book text **strictly before** the needle's `±local_pad` window and **strictly after** it, preserving:
      - Identical `needle`, `query`, `book`
      - Identical `±96` tokens around the needle (`local_context_hash` matches EXACTLY between 16K and 64K!)
      - Identical normalized depth (within `< 0.01` rounding to nearest 64-token page multiple!)
      - Identical needle offset mod 64 (so `centered` stays centered at the exact same intra-page offset, and `split` splits at the exact same token boundary!).
  - Returns `(cases, meta)` with `n_cases`, `lengths`, `total_probes`, `local_context_match_verified: True`, `skipped_too_long`.

#### 3. KU 4-Policy Wrapper
- `KU_W5_POLICIES = ("fixed_pack", "oldest_first", "newest_complete_chronological", "full_authorized_history")`
- `load_ku_w5_panel(data_path, tokenizer, *, seq_len, policy, max_items=None, page_size=64, prompt_mode="chat") -> tuple[list[Any], dict[str, Any]]`:
  - Reuses `hegelkv.v4.w4.contracts.load_ku_fixed_pack_items` / `load_ku_w4_items` without changing them.
  - Returns `(items, meta)` including exact length quantiles (`min`, `p50`, `p90`, `max`), `n_items`, `hard_cap`, `cohort_counts` (`complete`, `partial`, `absent`).

#### 4. BRIGHT StackExchange 7-Domain Streaming Loader
- `BRIGHT_REPO = "xlangai/BRIGHT"`
- `BRIGHT_PINNED_REV = "8c3fa985016abc6b0e914d82dd01950e0669c0b7"`
- `BRIGHT_DOMAINS = ("biology", "earth_science", "economics", "psychology", "robotics", "stackoverflow", "sustainable_living")`
- `@dataclass(frozen=True) class BrightDocument`:
  - `doc_id: str` (opaque string ID)
  - `content: str`
- `@dataclass(frozen=True) class BrightQuery`:
  - `query_id: str`
  - `query: str` (original query ONLY — no reasoning!)
  - `excluded_ids: tuple[str, ...]`
- `@dataclass(frozen=True) class BrightEvalLabels`:
  - `gold_ids: dict[str, frozenset[str]]` (query_id -> gold short-doc IDs; kept strictly DETACHED from retrieval inputs!)
- `load_bright_domain(bright_dir: str | Path, domain: str) -> tuple[list[BrightDocument], list[BrightQuery], BrightEvalLabels, dict[str, Any]]`:
  - Validates `domain in BRIGHT_DOMAINS`.
  - Loads `{bright_dir}/documents/{domain}-00000-of-00001.parquet` and `{bright_dir}/examples/{domain}-00000-of-00001.parquet` using `pyarrow.parquet` (fallback to `pandas.read_parquet` if pyarrow missing).
  - Never reads `reasoning` / `gold_answer` / `gold_content` into `BrightQuery`!
  - Returns `(documents, queries, eval_labels, meta)` where `meta` records `domain`, `revision`, `n_documents`, `n_queries`, `n_excluded_total`, `n_gold_total`, parquet SHA-256s if lightweight or byte sizes.
- `chunk_document_pages(token_ids: Sequence[int], *, page_size: int = 64) -> list[list[int]]`:
  - Splits a single document's token IDs into contiguous non-overlapping windows of length `<= page_size` (never mixes documents!).
- `tokenize_bright_corpus(documents: Sequence[BrightDocument], tokenizer, *, page_size: int = 64) -> tuple[list[str], list[list[int]], dict[str, Any]]`:
  - Returns `(doc_ids, doc_token_ids, stats)` ready to feed `CorpusPageBM25Store.from_documents(...)` cleanly.

### Verification Tests (`tests/v4/w5/test_w5_panels.py`)
Write thorough unit tests using synthetic temp NoLiMa & BRIGHT parquet fixtures (and real `/home/erzhu419/datasets/bright_se` read-only smoke if present!) covering:
1. `load_nolima_w5_placement_panel` produces 200 distinct items with ZERO overlap against excluded seeds `(1, 42, 511)` + W4 `fresh_confirm`, balanced across families, `split_kind == "placement_replication_w5"`.
2. `load_halo_falsifier_panel` produces paired `16K/64K × centered/split` probes where:
   - `centered` has `len(needle_pages) == 1` with positive intra-page margins;
   - `split` has `len(needle_pages) == 2` consecutive pages;
   - `local_context_hash` (`±96` tokens) matches 100% between 16K and 64K;
   - needle offset mod 64 matches between 16K and 64K!
3. `load_bright_domain` loads cleanly (test with synthetic parquet via `pyarrow` AND verify `BrightQuery` has no reasoning/gold attributes!). If `/home/erzhu419/datasets/bright_se/examples/biology-00000-of-00001.parquet` exists, also test reading `biology` schema/counts!
4. `chunk_document_pages` never mixes documents and handles empty / exact-multiple / trailing partial pages cleanly.

Run: `pytest tests/v4/w5/test_w5_panels.py -q` and confirm all pass before finishing.
Do NOT commit or push.
