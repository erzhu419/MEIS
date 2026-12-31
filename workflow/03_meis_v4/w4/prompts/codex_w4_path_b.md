# Codex Harness Prompt — Wave 4 Worker 4: Path B Public Causal Binding & Record-Density Scaling

Respond strictly in **English**.

## Goal
Implement:
1. `hegelkv/v4/w4/state.py`: one-pass, strictly payload-blind public two-hop binding index (`PublicCausalBindingIndex`: `B[(entity, role)] -> {initial, live, history}` and `D[alias] -> physical_record_pages`) with bounded seam carry (`<= 128` tokens) and exact payload-permutation equivariance.
2. `hegelkv/v4/w4/fixture_r6_load.py`: independent density-decoupled R6 benchmark generator (`16K/32`, `64K/32`, `64K/128`, `262K/128`, `262K/512`), 1 record per page, fixed true-support locations as `N` grows, held-out multi-token aliases, shared prefixes, paraphrased approvals, negated/revoked bindings, quoted false notices, historical queries, and deterministic pre-generation ambiguity filter.
3. `hegelkv/v4/w4/run_path_b.py`: CLI runner implementing `B0`..`B7` at `K=1` and `K=16`, standard retained/evicted `16K/64K` (`seed=511` confirm, `510` dev), held-out wording panel, and density scaling `64K (32 vs 128)` and `262K (128 vs 512)`.
4. `tests/v4/w4/test_w4_path_b.py`: comprehensive CPU unit tests.

Reference specification: `workflow/03_meis_v4/w3/attachments/MEIS_v4_Wave4_dispatch.md` (Section "B • Binding under load").

## Strict File Whitelist (DO NOT modify anything else!)
Create ONLY:
1. `hegelkv/v4/w4/state.py`
2. `hegelkv/v4/w4/fixture_r6_load.py`
3. `hegelkv/v4/w4/run_path_b.py`
4. `tests/v4/w4/test_w4_path_b.py`

**FORBIDDEN**: Do NOT touch `hegelkv/v4/w4/contracts.py`, `hegelkv/v4/w3/`, `remapkv/`, `paper*/`, `phase*/`, or any frozen file.

## Exact Requirements

### 1. `hegelkv/v4/w4/state.py`
- `BindingEntry` (frozen dataclass): `entity`, `role`, `version`, `alias`, `status` (`"active"` | `"revoked"`), `occurrence_order`, `source_page`.
- `PublicCausalBindingIndex`:
  - **One-pass streaming ingest** (`ingest(token_ids, tokenizer, *, visible_spans=None, page_size=64, carry_tokens=128)`):
    - First strips unauthorized spans (`visible_spans`) and calls `normalize_r6_payloads(...)` from `hegelkv.v4.w4.contracts` so **NO raw 4-digit payload code or digit-`4` payload feature EVER enters the index or parser**!
    - Scans public decoded clauses sequentially across pages using a bounded seam carry (`<= carry_tokens`), extracting:
      1. **Binding clauses (`B[(entity, role)]`)**: handles BOTH the original R6 grammar (e.g. `officially uses <alias>`, `reaffirms <alias>`, `updates/revises/approves <alias>`, `switches to <alias>`) AND paraphrased/generalized grammar (`designated vault is <alias>`, `now routes through <alias>`, `authorization transferred to <alias>`, `replaces ... with <alias>`).
      2. **Negation / Revocation / Quoted False Notices**: ignores quoted/hypothetical/reported false notices (e.g., text inside `"..."` / `'...'`, `Rumor:`, `Unverified:`, `Draft:`, `Previously claimed:`, `hypothetical`), handles explicit negation (`does not use`, `never authorized`), and records explicit revocations (`revokes <alias>`, `deprecates <alias>`) updating `status="revoked"`.
      3. **Exact temporal precedence**: tracks `initial` (first valid operative binding for `(entity, role)`) and `live` (latest valid operative non-revoked binding by `(occurrence_order)`), independently!
      4. **Record directory (`D[alias] -> tuple[int, ...]`)**: maps normalized public record alias headings (supporting multi-token names & shared prefixes via longest/exact boundary match) to physical page IDs. **Zero access to `directive_page`, `gold_page`, or `payload_positions`!**
  - `resolve(question_text: str) -> BindingResolution`:
    - Identifies `(entity, role)` and temporal intent (`"initial"` / `"historical"` vs `"live"` / `"current"`) strictly from `question_text`.
    - Returns raw resolved `alias`, `linked_pages` (`D[alias]`), `directive_page`, `stale_pages`, `status` (before any abstention fallback!).
  - `evict_raw_and_unapproved()`: clears raw tokens, caches, and summaries, keeping ONLY the compact typed binding dict `B` and alias directory `D`.
  - `swap_live_state_from(other: PublicCausalBindingIndex)`: directional cross-world intervention swapping live `(entity, role)` bindings while keeping `D` and archive payloads fixed (Arm `B7`).
  - `erase_live_state()`: removes operative updates leaving initial/empty live state (Arm `B6`).
  - `build_shuffled_binding(seed: int)`: returns a copy with shuffled alias->record links using the same public record pool (Arm `B4`).
  - `state_bytes` property: exact serialized byte size of `B` + `D`.

### 2. `hegelkv/v4/w4/fixture_r6_load.py`
- Independent density-decoupled R6 pair generator (`make_load_pair(...)`):
  - Exact matrix cells supported: `(16384, 32)`, `(65536, 32)`, `(65536, 128)`, `(262144, 128)`, `(262144, 512)`.
  - **Exactly 1 bank/vault record per page** (distinct physical pages).
  - **Fixed true-support locations as `N` grows at fixed length**: when generating `N=128` vs `N=32` at `64K`, or `N=512` vs `N=128` at `262K`, the true directive page, initial/live record pages, and support ordering stay at the exact same physical indices; ONLY filler pages are replaced with extra distractor records!
  - Supports `grammar="standard"` and `grammar="heldout_wording"` (unseen multi-token aliases with shared prefixes, paraphrased approval wording, quoted false notices, negated updates, revoked bindings, historical vs live queries).
  - Deterministic pre-generation ambiguity filter ensuring every generated pair has a unique gold live target, unique initial/stale target, and distinct 4-digit codes.
  - Also supports `permute_payloads(pair, seed)` for exact counterfactual payload-invariance checks.

### 3. `hegelkv/v4/w4/run_path_b.py`
CLI runner supporting:
- `--suite {w3_r6_retained,w3_r6_evicted,load_retained,load_evicted,heldout_wording}`
- `--eval-lens INT...`, `--num-records INT...`, `--eval-pairs INT`, `--k-values 1 16`
- `--arms ...` (`B0_w3_idf`, `B1_masked_idf`, `B2_record_random`, `B3_public_binding`, `B4_shuffled_binding`, `B5_located_regex`, `B6_erased_state`, `B7_swapped_state`)
- `--model-path Path` (Qwen or `tiny` CPU smoke), `--seed 511`, `--dtype bf16|fp16|fp32`, `--device auto|cuda|cpu`, `--route-only`, `--output-json Path`, `--dry-run`.
- For retained `K=16`: `B3` places resolved payload + directive pages first, then fills remaining `14` distinct slots via `B1` masked IDF (`SparsePostingStore` with `mask_r6_payloads=True`).
- For `K=1` evicted controls: runs `B3` (captured), `B6` (erased), `B7` (swapped live state), and `B5` (located regex positive control on original grammar ONLY, marked explicitly as control).
- Logs: `directive_detected`, `heading_detected`, `active_and_directive_hit`, `live_hit`, `initial_hit`, `linked_payload_hit`, `stale_included`, `both_world_exact`, `stale_copy_rate`, `payload_perm_route_changes`, `state_bytes`, `ingest_ms`, `route_ms`, plus `assert_finite_json`.

### 4. `tests/v4/w4/test_w4_path_b.py`
Must test:
- **Exact payload-permutation equivariance (`0` route changes across 3 independent random payload permutations)** on BOTH `remapkv.regime2.stage0a_benchmark.make_pair` (TinyTokenizer) AND `fixture_r6_load.make_load_pair`.
- One-pass parsing across 64-token page boundaries (`carry_tokens=128`).
- Quoted false notices ignored, negations ignored, revocations handled, shared-prefix multi-token aliases disambiguated, historical vs live queries resolved independently.
- Density scaling invariant: true support page locations identical between `64K/32` and `64K/128`.
- `B6` erased state / `B7` swapped state directional behavior.
- `run_path_b.py --dry-run` and tiny CPU `--route-only` test.

## Verification
Run: `pytest -q tests/v4/w4/test_w4_path_b.py`
Check `git status --short` (ONLY the 4 whitelisted files).
