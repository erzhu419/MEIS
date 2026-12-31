You are Codex (`gpt-6.3-astra @ ultra`) implementing **MEIS v4 Wave 5 — Worker A3 (`binding` & `fixture_r6_w5`)**.
Respond in concise **English**.

### Repository & Worktree
- Working directory: `/home/erzhu419/mine_code/MEIS/.meis_v4_wt`
- Base commit: `4bf76e5` (branch `meis-v4-deep-exploration`)
- Read-only references you may inspect (DO NOT MODIFY):
  - `workflow/03_meis_v4/w4/attachments/MEIS_v4_Wave5_dispatch.md` (Sections 0, 3)
  - `hegelkv/v4/w4/state.py`
  - `hegelkv/v4/w4/fixture_r6_load.py`
  - `hegelkv/v4/w4/run_path_b.py`

### Strict File Whitelist (ONLY create/edit these files)
1. `hegelkv/v4/w5/binding.py`
2. `hegelkv/v4/w5/fixture_r6_w5.py`
3. `tests/v4/w5/test_w5_binding.py`

### Hard Boundaries
- **DO NOT** modify anything outside the whitelist (zero edits to `hegelkv/v4/w4/*`, `hegelkv/v4/w3/*`, `remapkv/`, or sibling W5 modules).
- **Zero gold/directive leakage**: `FastPublicBindingIndex` may ONLY receive public token IDs (masked before lexing; all digits replaced by `'X'`) and the public question text after ingest.
- **Exact parity with W4**: `FastPublicBindingIndex` MUST produce **identical** `(B, D, serialize())` to W4's `PublicCausalBindingIndex` on EVERY standard, heldout_wording, and edge-case fixture (quotes, possessives, contractions, revocations, drafts/rumors, negations, digit-splits across pages, timestamps, unterminated final lines), AND exact invariance under 3 code permutations!

### Exact Requirements

#### 1. `hegelkv/v4/w5/binding.py`
Root-cause speed issue in W4 `hegelkv/v4/w4/state.py`: per-token `tokenizer.decode([i])` and per-page `normalize_r6_payloads(...)` inside Python loops caused ingest latencies of ~128 ms (16K), ~520 ms (64K), and ~1,993 ms (262K).

Build `TokenPieceCache` + `FastPublicBindingIndex`:
- `TokenPieceCache`:
  - Keyed by tokenizer identity (cache `token_id -> raw_piece`, `token_id -> masked_piece` where every `\d` is replaced by `'X'`, plus per-token flags `has_digit`, `has_delim`, `has_trigger`).
  - Built **lazily on demand OR eagerly** via `TokenPieceCache.build(tokenizer)` (when tokenizer has `get_vocab()` / `vocab_size`, cache common token IDs quickly or populate lazily per unseen ID with dict lookup — NEVER re-call `tokenizer.decode([tid])` for an already-seen token ID!).
  - Note: for cross-token 4-digit record masking matching `normalize_r6_payloads`, remember `state.py`'s `_public_pages` already replaces ALL residual digits with `'X'` (`re.sub(r"\d", "X", ...)`), so replacing every digit inside each cached token piece with `'X'` yields the exact same masked string whenever `normalize_r6_payloads` only alters digits! Verify this carefully for edge cases (e.g., if `normalize_r6_payloads` replaced a non-digit substring or placeholder `'X'` — double check W4's `normalize_r6_payloads`!). Specifically, in W4 `state.py`: `masked = normalize_r6_payloads(batch, tokenizer, page_size=width, placeholder="X")`; `pieces = [re.sub(r"\d", "X", tokenizer.decode([i])) for i in masked]`. Any token matched by `_R6_RECORD`'s 4-digit capture group has its digits replaced with `'X'`; if a token overlaps digits AND surrounding non-digit text (e.g., `":1234"`), `normalize_r6_payloads` replaced the ENTIRE token with `'X'`, whereas digit-only masking gives `":XXXX"`. Handle that cleanly:
    - Fast path: if a page contains NO `_R6_RECORD` match (or check using `has_digit` + concatenated masked text regex check on digit-bearing pages only!), return the cached digit-masked pieces directly!
    - Rare overlap path (only when a token containing a 4-digit code also has non-digit chars matched by `_R6_RECORD`): apply exact token-offset span replacement matching `normalize_r6_payloads` using the cached `raw_piece` lengths (no `tokenizer.decode` calls needed!).
    - This gives **100% EXACT character-for-character parity** with W4 while avoiding 99%+ of slow calls!
  - Expose `cache_bytes` (estimated UTF-8 + dict overhead bytes) and `build_ms`.
- `FastPublicBindingIndex`:
  - Same API as `PublicCausalBindingIndex`: `B`, `D`, `ingest(token_ids, tokenizer, *, visible_spans=None, page_size=64, carry_tokens=128, token_cache=None)`, `resolve(question_text)`, `evict_raw_and_unapproved()`, `swap_live_state_from(other)`, `erase_live_state()`, `build_shuffled_binding(seed)`, `serialize()`, `state_bytes`.
  - Also records `ingest_ms`, `scan_ms`, `parse_ms`, `pages_skipped_fast`, `pages_parsed`, `cache_bytes`, `cache_build_ms`.
  - Fast scanning optimizations:
    - Skip neutral pages completely if they contain NO trigger characters/keywords (e.g., no `project`, `vault`, `locker`, `cabinet`, `bank`, `record`, `X` from digits, quotes, or action verbs) AND `pending` carry buffer is empty AND page ends cleanly on a clause delimiter (`\n`, `.`, `!`, `?`, `;`).
    - When `pending` is empty and a line inside a page matches trivial neutral filler with no trigger, skip regex evaluation immediately.
    - Keep `_clauses` cross-page carry strictly bounded by `carry_tokens <= 128` and cut strictly at visibility gaps (never concatenate across cuts!).
    - Reuse W4's exact `BindingEntry`, `BindingState`, `BindingResolution` dataclasses from `hegelkv.v4.w4.state` so downstream callers stay 100% interoperable!
    - Strict **duplicate heading / conflicting** check in `resolve()`:
      - Keep `self.D` storing all distinct pages for an alias (matching W4 parity).
      - In `resolve(question_text, *, strict_conflict: bool = False)` (default `False` for exact W4 parity, OR also expose `resolve_strict(question_text)` / check `len(linked) > 1` when `strict_conflict=True`): if `len(linked) > 1` and `strict_conflict=True`, return `BindingResolution(status="conflicting", alias=entry.alias, linked_pages=(), directive_page=entry.source_page, entity=entity, role=role, intent=intent)` — never silently pick the first page!
      - Also support `ambiguous` (multiple matching `(entity, role)` keys OR multiple entities OR multiple roles), `revoked` (no active live/initial entry), `missing` (no matching entity/role), `unlinked` (alias missing from `D`).
      - Add `resolve_typed(question_text, *, strict_conflict: bool = True)` returning a dict/dataclass with `abstained: bool`, `status`, `resolution`, `selected_pages` (`tuple[int, ...]`, strictly length 1 on `"active"`, length 0 on abstention!).
  - Target speed: **>= 5–10× faster** than W4 `PublicCausalBindingIndex.ingest()` on 16K and 64K archives!

#### 2. `hegelkv/v4/w5/fixture_r6_w5.py`
Build the Wave 5 R6 fixtures using fresh seeds (`601` dev, `611` confirmation — strictly disjoint from W4's `511`):
- Re-export/wrap `make_w5_load_pair(tokenizer, seq_len, num_records, seed=611, *, index=0, page_size=64, grammar="standard", historical=None)` calling `hegelkv.v4.w4.fixture_r6_load.make_load_pair` (ensuring `seed != 511` or allowing explicit dev override).
- `make_shared_multiproject_archive(tokenizer, seq_len, num_projects, *, vault_count=None, seed=611, archive_index=0, page_size=64)`:
  - Supports `(65536, 32)`, `(65536, 128)`, `(262144, 32)`, `(262144, 512)`.
  - **Holds `vault_count` FIXED within length**:
    - `65536` -> `vault_count = 128` (whether `num_projects == 32` or `128`).
    - `262144` -> `vault_count = 512` (whether `num_projects == 32` or `512`).
  - Creates `num_projects` independent projects with distinct names (e.g., `Project P001` .. or combinations of words matching `_PROJECT = r"\bProject\s+([a-z][a-z_-]*)\b"` — NOTE: NO digits in project names so W4/W5 `_PROJECT` regex matches every project cleanly! Use alphabetic word pairs or distinct syllables like `Alpha`, `Beta`, `Alder`, `Aspen`, ..., `Amberfox`, `Bluewolf`, etc. — verify uniqueness!).
  - Assigns each scored project independent, non-colliding `initial` and `live` vault records drawn from the fixed `vault_count` pool!
  - Produces **32 distinct scored questions per archive** (16 `current` + 16 `initial`, balanced across projects, NO direct vault questions — every question asks for a project's code!).
  - Returns `SharedArchiveFixture` dataclass containing `prefix_ids`, `archive_text`, `questions` (tuple of `SharedQuestion(question_id, project, role, intent, question_text, question_ids, answer, answer_ids, gold_page, initial_page, live_page, directive_page, init_page)`), `seq_len`, `vault_count`, `num_projects`, `archive_record_pages`, `payload_positions`.
- `make_abstention_panel(tokenizer, *, seq_len=16384, seed=611)`:
  - Exactly **128** negative/abstention queries (32 each of 4 categories):
    1. `role_ambiguity` (32): project has both `vault` AND `cabinet` (or `locker`), question omits the role!
    2. `duplicate_heading` (32): same heading alias appears on **2 distinct record pages** with different 4-digit codes -> must return `status="conflicting"` under `strict_conflict=True`!
    3. `missing` (32): question asks for a project absent from the archive!
    4. `revoked` (32): project's approval was explicitly revoked with no active fallback -> `status="revoked"`!
  - Returns list of `AbstentionCase(case_id, category, expected_status, prefix_ids, question_text, question_ids, forbidden_codes)`.
  - Guarantees `0` unauthorized resolves when passed through `FastPublicBindingIndex.resolve_typed(..., strict_conflict=True)`.
- **`M1–M5` minimal-reconstruction builder** (`build_minimal_reconstruction_arms`):
  - Given `doc` (world from `LoadPair`), `resolved_page: int`, `directive_page: int`, `masked_idf_pages: Sequence[int]`, `eligible_pages: Sequence[int]`, `tokenizer`, `prefix_ids: Sequence[int]`, `page_size: int = 64`, `k: int = 16`, `seed: int = 611`:
  - Freezes selection **before** constructing the post-selection intervention!
  - Produces 5 matched arms (`dict[str, ReconstructionArm]`):
    - `M1_K1`: `(resolved_page,)`, unmodified prefix.
    - `M2_K2`: `(resolved_page, directive_page)` (deduped), unmodified prefix.
    - `M3_K16_neutral`: exact same 16 physical page IDs as `M4_K16_competing` (`resolved_page`, `directive_page`, + 14 competing authorized record pages chosen from `archive_record_pages` / `masked_idf_pages` excluding `resolved_page` and `directive_page`, falling back to eligible pages if needed), EXCEPT the **14 extra slots' page contents** in the modified `prefix_ids` copy are replaced with **equal-length neutral filler** (exact 64 tokens per page, zero digits, zero vault headings!).
    - `M4_K16_competing`: exact same 16 physical page IDs, unmodified prefix (real 14 competing authorized records!).
    - `M5_K16_masked_competing`: exact same 16 physical page IDs, unmodified structure of the 14 competing records, EXCEPT every 4-digit payload inside those 14 extra slots is replaced with non-numeric masked tokens (`"XXXX"` or non-numeric equal-length tokens preserving EXACT 64-token page length — `resolved_page` and `directive_page` untouched!).
  - Also exposes `M0_K16_orig_b3` helper note: callers can also run original B3 K16 `(resolved_page, directive_page) + masked_idf_pages`.
  - Guarantee in tests that `M3`, `M4`, `M5` have:
    - IDENTICAL `page_ids` (same 16 physical page coordinates!)
    - IDENTICAL `len(prefix_ids)` (exact same token count and page boundaries!)
    - IDENTICAL `resolved_page` and `directive_page` tokens!
    - Differ strictly in the 14 distractor slots (`neutral` vs `competing` vs `digit-masked competing`).

### Verification Tests (`tests/v4/w5/test_w5_binding.py`)
Write thorough unit tests covering:
1. Exact `(B, D, serialize())` parity between `FastPublicBindingIndex` and W4 `PublicCausalBindingIndex` on:
   - `standard` and `heldout_wording` LoadPairs at `16K` (multiple indices, including revocations, quotes, negations, drafts, historical intents)
   - Cross-page digit splits, possessives/contractions, unterminated final lines, visibility span gaps!
   - Non-digit overlapping token edge case (e.g., `":1234"` token if tokenizer produces one or synthetic mock tokenizer).
2. Exact invariance under 3 payload permutations (`permute_payloads`).
3. Speed check: `FastPublicBindingIndex.ingest` (with warm `TokenPieceCache`) is substantially faster than W4 `PublicCausalBindingIndex.ingest` on `64K` (print measured speedup ratio in test!).
4. `resolve_typed(..., strict_conflict=True)` returns `abstained=True` and `selected_pages=()` on ALL 128 cases of `make_abstention_panel` (32 each of `role_ambiguity`, `duplicate_heading`, `missing`, `revoked`).
5. `make_shared_multiproject_archive` holds `vault_count` fixed within length (`128` at `64K`, `512` at `262K`), creates 32 distinct scored current/initial questions, and `FastPublicBindingIndex` resolves 100% of them to the exact gold page! (Test with small mock/tiny tokenizer or fast 64K run.)
6. `build_minimal_reconstruction_arms` verifies identical coordinates, lengths, resolved page, and directive page across `M3`, `M4`, `M5`, zero digits in `M3` extra slots, zero digits in `M5` extra slots while keeping headings, real digits intact in `M4`.

Run: `pytest tests/v4/w5/test_w5_binding.py -q` and confirm all pass before finishing.
Do NOT commit or push.
