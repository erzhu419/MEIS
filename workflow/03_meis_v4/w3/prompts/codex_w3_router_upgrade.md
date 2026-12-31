# Surgical Codex Harness: Wave 3 Router Upgrade (`R1_idf_lexical`, `R1_hybrid_idf`, & Pluggable Track 7D Serving Router)

Please respond strictly in **English**.

## Objective
Add two zero-training, zero-extra-index-bytes retrieval upgrades (`idf_lexical` and `hybrid_idf`) to the Wave 3 page scout and make Track 7C (`3.2_router`) and Track 7D (`3.4_serving`) accept explicit router/arm selection flags while preserving 100% backward compatibility with existing defaults and all existing tests.

## File Whitelist (STRICT — DO NOT TOUCH ANY OTHER FILE)
1. `hegelkv/v4/w3/scout.py`
2. `hegelkv/v4/w3/run_t7.py`
3. `hegelkv/tests/test_w3_route_budget.py`
4. `hegelkv/tests/test_w3_serve_runtime.py`

## Hard Anti-Drift & Protected Boundary Ban
- Do NOT modify any file outside the 4-file whitelist above.
- Do NOT change existing defaults (`--serving-router` defaults to `"semantic"`, `--serving-arms` defaults to `None`, `--router-arms` defaults to `None`).
- Do NOT alter `lexical_scores`, `route_lexical_only`, `SemanticPageScout.scan`, `SemanticPageScout.route`, or existing `runtime.py` behavior.
- Do NOT use `gpt-6.2` or add external dependencies (pure PyTorch + stdlib only).
- Do NOT weaken or remove any existing test assertions.

## Exact Specification

### 1. `hegelkv/v4/w3/scout.py`
1. Add method `ScoutIndex.idf_lexical_scores(self, question_ids: _Ids) -> Tensor`:
   - Compute exact page document frequency over existing binary `(token, page)` postings:
     ```python
     df = torch.bincount(self.posting_tokens.long(), minlength=self.vocab_size)
     n_pages = max(len(self.page_vectors), 1)
     idf = torch.log((n_pages + 1.0) / (df.float() + 1.0)) + 1.0
     ```
   - Deduplicate `question_ids` using the exact same boolean `present` mask pattern as `lexical_scores` (handle empty/device properly).
   - Accumulate `idf[self.posting_tokens.long()]` into per-page float tensor using `index_add_` masked by `present[self.posting_tokens.long()]`.
   - Normalize by `idf[present].sum().clamp_min(1e-6)` so every score lies in `[0, 1]`. Zero extra index bytes, zero training.
2. Add function `route_idf_lexical(question_ids: _Ids, index: ScoutIndex, eligible_pages: _Ids, *, top_k: int = 16, neighbor_radius: int = 0) -> Route`:
   - Calls `scores = index.idf_lexical_scores(question_ids)`.
   - Masks ineligible pages to `-torch.inf` using `eligible_page_mask(eligible_pages, len(scores), scores.device)`.
   - Returns `_route(_shortlist(scores, neighbor_radius), scores, top_k, "idf_unigram", index.posting_bytes)`.
3. Add function `route_hybrid_idf(question_ids: _Ids, index: ScoutIndex, eligible_pages: _Ids, model: SemanticPageScout, *, top_k: int = 16, neighbor_radius: int = 0, semantic_weight: float = 0.2) -> Route`:
   - Calls `scan = model.scan(question_ids, index, eligible_pages, neighbor_radius=0)`.
   - Computes `idf_scores = index.idf_lexical_scores(question_ids)`.
   - Computes raw semantic channel `sem = scan.weights @ scan.matches` (shape `[P]`).
   - Min-max normalizes `sem` over finite eligible entries (`eligible = eligible_page_mask(eligible_pages, len(sem), sem.device)`):
     - If `eligible.any()`: compute `lo = sem[eligible].min()`, `hi = sem[eligible].max()`, `span = hi - lo`; if `span > 1e-6`, `sem_norm = ((sem - lo) / span).clamp(0.0, 1.0)`, else `sem_norm = torch.zeros_like(sem)`. Else `sem_norm = torch.zeros_like(sem)`.
   - Combines `scores = idf_scores + semantic_weight * sem_norm`.
   - Masks ineligible entries to `-torch.inf`.
   - Returns `_route(_shortlist(scores, neighbor_radius), scores, top_k, "hybrid_idf", index.index_bytes + index.posting_bytes)`.

### 2. `hegelkv/v4/w3/run_t7.py`
1. Add constants:
   - `SERVING_ROUTERS = ("semantic", "lexical", "idf_lexical", "hybrid_idf")`
   - `ROUTER_ARMS = ("legacy_quest_hiertree", "R0_quest_hiertree", "legacy_snapkv", "R0_snapkv", "R1_lexical", "R1_idf_lexical", "R1_hybrid_idf", "R1_semantic", "R2_fixed_8", "R2_fixed_16", "R2_fixed_32", "R2_adaptive", "R2_shuffled")`
2. Update `parse_args`:
   - Add `--serving-router` (`choices=SERVING_ROUTERS`, `default="semantic"`).
   - Add `--serving-arms` (`nargs="+"`, `default=None`, `help="optional subset of serving arms"`).
   - Add `--router-arms` (`nargs="+"`, `default=None`, `help="optional subset of 3.2_router arms"`).
   - Validate `--serving-arms` entries are a subset of `SERVING + STATE_CONTROLS` (preserve canonical order, deduplicate cleanly or raise `p.error`).
   - Validate `--router-arms` entries are a subset of `ROUTER_ARMS` (raise `p.error` on unknown).
3. Update `_serving_arms(args, suite)`:
   - Compute canonical list `available = SERVING + (STATE_CONTROLS if args.stateful_evicted_control and suite == "r6_evicted" else ())`.
   - If `args.serving_arms is None`: return `available` (exact existing behavior).
   - Else: `requested = set(args.serving_arms)`; return `tuple(a for a in available if a in requested)`. Raise `ValueError` if empty when called.
4. Update `_scout(job, scout, *, train_adapter: bool = True)`:
   - Instantiate `model = scout.SemanticPageScout(job.engine.model.model.embed_tokens)`.
   - If `not train_adapter`: return `model.eval().requires_grad_(False)` directly (no checkpoint load, no synthetic training).
   - Otherwise keep exact existing logic (load `--scout-checkpoint` or run `train_scout_adapter`).
5. Update `stage_router` and `_router_cohort`:
   - When `args.router_arms is None`: keep the exact existing 11 arms (`legacy_*`, `R0_*`, `R1_lexical`, `R1_semantic`, `R2_*`) unchanged!
   - When `args.router_arms is not None`:
     - `active = set(args.router_arms)`
     - `need_legacy = any(a.startswith(("legacy_", "R0_")) for a in active)`
     - `need_r2 = any(a.startswith("R2_") for a in active)`
     - `need_semantic = need_r2 or ("R1_semantic" in active) or ("R1_hybrid_idf" in active)`
     - Pass `train_adapter=need_semantic` to `_scout`.
     - Skip `_calibrate` entirely if `not need_r2`.
     - In `_router_cohort`, skip `engine.prefill_prefix` / `_legacy` / `vote.route_question_gpu` when `not need_legacy` (and only assert R0 parity when BOTH `legacy_<method>` and `R0_<method>` are active!).
     - Only compute `R1_lexical`, `R1_idf_lexical`, `R1_hybrid_idf`, `R1_semantic`, and `R2_*` when requested (keep `ingest_ms` consistent: `prefill_ms` for `legacy_*`/`R0_*`, `index_ms` for `R1_*`/`R2_*`).
     - In `R2_shuffled`, only run `_shuffled_budgets` when `"R2_shuffled" in active`.
     - Emit only arms in `active`! (Ensure `routes` preserves canonical order.)
     - Note: in `stage_router`, `require_siblings` should still import `layout, replay, vote, scout, budget` cleanly (no breaking changes to tests).
6. Update `stage_serving` and `_serving_factory`:
   - Inside `stage_serving`, decide `need_adapter = args.serving_router in ("semantic", "hybrid_idf")` (if `args.serving_arms` only contains `native_full_kv` / `sink_heavy_hitter_eviction` / `STATE_CONTROLS`, still harmless to skip training when `not need_adapter`). Pass `train_adapter=need_adapter` to `_scout(job, scout, train_adapter=need_adapter)` and pass `scout` module into `_serving_factory` (or import `scout` cleanly inside `_serving_factory`).
   - Inside `_serving_factory`:
     - When routing (not `STATE_CONTROLS`):
       - `"semantic"`: `model.route(case.question, index, case.eligible, top_k=k)`
       - `"lexical"`: `scout.route_lexical_only(case.question, index, case.eligible, top_k=k)`
       - `"idf_lexical"`: `scout.route_idf_lexical(case.question, index, case.eligible, top_k=k)`
       - `"hybrid_idf"`: `scout.route_hybrid_idf(case.question, index, case.eligible, model, top_k=k)`
     - Set `counts["scout_bytes"] = 0` when `args.serving_router in ("lexical", "idf_lexical")` (since no learned adapter weights are required for pure lexical routing; keep `rt.tensor_bytes(list(model.parameters()))` for `"semantic"` and `"hybrid_idf"`).
     - Note: also remember in `raw_archive`/`warm_hybrid`/`retrieved_text_contiguous_prefill`/`b_static_packed`, `index = archive.build_index(model)` still builds the sparse posting lists via `model.build_index` cleanly without using the adapter!

### 3. Tests (`hegelkv/tests/test_w3_route_budget.py` & `hegelkv/tests/test_w3_serve_runtime.py`)
- In `test_w3_route_budget.py`: add tests verifying:
  - `idf_lexical_scores` down-weights boilerplate tokens shared across all pages and ranks the page containing a rare query token strictly #1, with scores in `[0, 1]`.
  - `route_idf_lexical` respects `eligible_pages` (never returns ineligible page) and sets `selector_name="idf_unigram"`, `index_bytes == index.posting_bytes`.
  - `route_hybrid_idf` returns finite scores, respects `eligible_pages`, handles constant semantic channel without NaN, sets `selector_name="hybrid_idf"`, `index_bytes == index.index_bytes + index.posting_bytes`.
- In `test_w3_serve_runtime.py`: add tests verifying:
  - CLI parses `--serving-router`, `--serving-arms`, and `--router-arms`, and rejects invalid values.
  - Tiny CPU end-to-end `run_t7.main` (or direct `stage_serving` / `stage_router` helper call) with `--serving-router idf_lexical --serving-arms raw_archive` confirms `scout_bytes == 0` and `selector_name == "idf_unigram"`, and `--serving-router hybrid_idf --serving-arms raw_archive` confirms `selector_name == "hybrid_idf"`.
  - Tiny CPU `stage_router` with `--router-arms R1_lexical R1_idf_lexical R1_hybrid_idf` emits exactly those 3 arms without running `legacy`/`R0`/`R2`.

## Verification Command (MUST RUN & PASS)
```bash
python3 -m pytest hegelkv/tests/test_w3_*.py -q
git diff --stat
```

Return a concise English summary listing changed files, exact pytest result, and any caveats.
