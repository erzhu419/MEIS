You are Codex (`gpt-6.3-astra @ ultra`) implementing **MEIS v4 Wave 5 — Worker B1 (`run_t9a_sparse.py` & `run_t9a_diagnostics.py`)**.
Respond in concise **English**.

### Repository & Worktree
- Working directory: `/home/erzhu419/mine_code/MEIS/.meis_v4_wt`
- Base commit: `4bf76e5` (branch `meis-v4-deep-exploration`)
- Read and build directly on the Wave 5A modules (DO NOT modify them):
  - `hegelkv/v4/w5/contracts.py`
  - `hegelkv/v4/w5/postings.py`
  - `hegelkv/v4/w5/gate.py`
  - `hegelkv/v4/w5/expand.py`
  - `hegelkv/v4/w5/panels.py`
- Read-only references:
  - `workflow/03_meis_v4/w4/attachments/MEIS_v4_Wave5_dispatch.md` (Sections 2 & 4)
  - `hegelkv/v4/w4/run_path_a.py`
  - `hegelkv/v4/w4/semantic.py`
  - `hegelkv/v4/w4/expansion.py`

### Strict File Whitelist (ONLY create/edit these files)
1. `hegelkv/v4/w5/run_t9a_sparse.py`
2. `hegelkv/v4/w5/run_t9a_diagnostics.py`
3. `tests/v4/w5/test_w5_t9a.py`

### Hard Boundaries
- **DO NOT** modify any file outside the whitelist (zero edits to `w3/`, `w4/`, `w5/` Wave A modules, `remapkv/`, `paper*/`).
- **No generated cues ever enter the reader.**
- **Zero item/suite/gold metadata enters selectors or gates.**
- Primary scientific contrasts use `Gsafe`. Deployment default `D` replay uses identical `ranked_proposal_ids`, `physical_read_ids`, `prompt_hash`, and `prefix_hash`!
- Keep `top_k=16`, `pool_k=64`, `page_size=64`, `sink_tokens=64`, `local_window=512`.

### Exact Requirements

#### 1. `hegelkv/v4/w5/run_t9a_sparse.py`
CLI entry point: `python -m hegelkv.v4.w5.run_t9a_sparse`.
Supported locked arms:
- `S0`: Original A2 IDF (`Wave5PostingStore.route_idf` on unwrapped-false raw store, matching W4 A2 exactly).
- `S1`: Wrapper-stripped & content-matched IDF (`route_content_idf` with identical wrapper masks and `_is_content_term` normalization as A3).
- `S2`: A3 BM25 (`route_bm25` content-only positive-only BM25, matching W4 A3).
- `S3`: Original A7 combined ranking (`QueryAssociativeExpander.route_with_expansion(..., mode="rrf")` — keep W4 A7 exact!).
- `S4`: Original A7 expansion-only, positive terms only (`route_with_expansion(..., mode="expansion_only")` filtered to positive scores only!).
- `S5`: `L + E1` with 31-cyclic-shift lexical co-location gate (`colocation_gate` + `expand_item_e1` + `score_combined_sparse`).
- `S6`: `L + E2` with 31-cyclic-shift lexical co-location gate (**primary candidate**!).
- `S7`: `S6` with `max_idf_gate` (`df / N <= 0.01`) instead of co-location gate.
- `S8`: `S6` null — deranged other-query expansion logits (`build_pre_filter_derangement` across semantic families!) **before** archive filtering; reapply filters on the receiving archive, preserving recipient's original `L` and gate decision! Also compute and log same-count & df-bin matched random cue sensitivity (`sample_df_matched_random_cues`) and report any shortage honestly!
- `S9`: `S6` with no lexical channel on weak support (`weak_lex_weight=0.0`), unchanged on strong support.
- `D0_halo16`, `D0_nohalo`, `D0_halo16_shuf`, `D0_nohalo_shuf`: A4 BGE dense controls with matched shuffles (`halo=16` and `halo=0`).
- `D1`: Optional dense hybrid — strong takes `L`, weak takes ONLY `E2` and `BGE` (no lexical votes), rank by equal RRF at `k=60` over positive `E2` and best 64 dense pages, fixed `halo=0`. Clearly tagged `cost_tier="dense_hybrid"`.
- `legacy_snapkv`, `legacy_quest_hiertree`: reuse W4 `_legacy_routes` cleanly.

Supported suites/stages:
- `--suite nolima` with `--split` in `("dev_w3", "fresh_confirm_w4", "stress_64k", "placement_replication_w5")`
  - `placement_replication_w5` loads `load_nolima_w5_placement_panel(..., n_items=200, seed=611)`.
  - `--crossover-n 100` selects balanced first 100 items via `select_balanced_crossover_subset` (for 3B crossover, matching prompts and logging `source_span` / `prefix_hash`).
- `--suite longmemeval_ku` with `--ku-policy` in `("fixed_pack", "oldest_first", "newest_complete_chronological", "full_authorized_history")`.
- Flags: `--stage`, `--suite`, `--split`, `--ku-policy`, `--data-dir`, `--model-path`, `--bge-path`, `--eval-lens`, `--n-items`, `--crossover-n`, `--seed` (default `601` for dev, `611` for confirmation), `--dtype`, `--device`, `--arms`, `--reader-layout` (`Gsafe` | `D`), `--replay-d-arms` (optional list of arms to also replay under `D` with identical manifest & assert `paired_hash` equality!), `--skip-reader`, `--skip-d1-gate-check`, `--output-json`, `--dry-run`.

Mandatory diagnostics & stop-rules (per Turn 12):
- Record per-item:
  - `ranked_proposal_ids` (up to 64), `selected_before_padding` (up to 16 positive hits), `neutral_padding_pages` (separate!), `physical_read_ids` (after optional padding, deduplicated chronological), `hit@16`, `hit@64`, `hit@16_before_pad`, `mrr`, `proposal_mrr`, `full_needle_coverage@16`, `contains_ci`/`em_ci` (or KU `ans_substr`, `ans_substr_num`, `token_f1`, `latest_rec`, `all_evid_rec`, `evidence_cohort`).
  - Gate diagnostics: `gate_strong`, `gate_empty`, `gate_c1`, `gate_p_value`, `gate_mode`, `branch`, `n_ties_at_16`, `real_support_size`.
  - Expansion diagnostics: `e1_terms`, `e2_terms`, `mediators`, `cue_novelty`, `cue_evidence_by_stage` (computed post-freeze in evaluator only!), `null_cache_bytes`, `expand_e1_ms`, `expand_e2_ms`, `gate_ms`, `route_ms`, `ingest_ms`.
- Dev screen stop-rule summary (computed when `--skip-reader` on combined/single 16K dev panels):
  - `s6_pool_at_64` (stop large generation sweep if `< 0.60`), `s6_hit_at_16` (mark ranking failure if pool `>= 0.60` and hit@16 `< 0.45`).
  - `d1_eligibility`: `e2_plus_nohalo_bge_pool_union_rate >= 0.75` AND `new_support_over_e2_pp >= 10.0` (keep D1 a separate cost tier!).
- Write `result.json` cleanly via `assert_finite_json` (`allow_nan=False`), refuse to overwrite existing output file unless `--overwrite`.
- Also support `--save-manifests-dir` (or store `ranked_proposal_ids` / `physical_read_ids` in `result.json` so `run_t9a_diagnostics.py` and 3B crossover can replay identical manifests!).
- **IMPORTANT**: Make sure `S8` pre-filter derangement keeps logits on CPU only temporarily per batch/panel (and frees them cleanly after deriving `S8` terms so host RAM stays low!). For tiny/smoke tests, support `--model-path tiny` and `--bge-path tiny`.
- Remember: in `run_t9a_sparse.py`, when `S6` is run in `--skip-reader` mode, it still loads Qwen for `QueryAssociativeExpander` (because `S3/S4/S5/S6/S7/S8/S9/D1` need the frozen LM expansion probe), while pure lexical arms (`S0/S1/S2`) skip Qwen when `--skip-reader`!

#### 2. `hegelkv/v4/w5/run_t9a_diagnostics.py`
CLI entry point: `python -m hegelkv.v4.w5.run_t9a_diagnostics`.
Modes (`--mode halo | reader_bottleneck`):

- **Mode `halo` (retrieval-only Halo falsifier)**:
  - Loads `load_halo_falsifier_panel(nolima_dir, tokenizer, n_cases=100, seed=611, lengths=(16384, 65536))`.
  - Crosses `16K / 64K` × `centered / split` × `halo (0, 16)` × `(real, same-halo shuffled query)`.
  - Uses `CompactSemanticIndex` (`--bge-path`, supports `tiny` for tests!).
  - Logs per probe: `gold_rank`, `best_neighbor_rank` (immediate `gold ± 1` eligible page), `neighbor_only_capture` (`gold` NOT in top-16 while immediate neighbor IS in top-16), `duplicate_adjacent_hits`, `n_gold_pages`, `full_coverage@16`, `hit@16`, `hit@64`, `center_score` (score of gold page before vs after distractor extension 16K -> 64K!).
  - Summary attribution: computes transfer of center misses to immediate neighbor-only hits specifically under `halo=16` vs `halo=0` (and `centered` vs `split`) to test wrong-page attribution vs cross-boundary context!

- **Mode `reader_bottleneck` (4-condition reader intervention on 100 matched 16K questions)**:
  - Takes `--route-manifest-json` (a `run_t9a_sparse.py` result JSON containing routes for `S6`, `S3`, `D0_halo16`, or any specified `--arms`, on the exact same 16K panel!).
  - Supports `--model-path` (1.5B or 3B, or `tiny`) with `Gsafe`.
  - Reuses the exact route manifests (no re-routing!).
  - Runs 4 matched conditions per item (and logs conditional answers in `complete`, `incomplete`, and common `complete` intersection strata!):
    1. `natural`: exact routed top-16 pages.
    2. `replaced_miss`: on incomplete/missed cases, replace the lowest-ranked non-evidence pages with required gold needle pages at fixed `K=16` (evaluator-only intervention!). On already-complete cases, identical to `natural`.
    3. `forced_needle_only`: ONLY the required needle page(s) (minimal support, no competing retrieved pages — still keeping sink & tail under `Gsafe`!).
    4. `forced_evidence_plus_neutral`: same fixed `K=16` budget as `natural`, keeping the required needle page(s) and replacing all other slots with neutral equal-length filler tokens (zero competing narrative!).
  - Summary reports `contains_ci`, `em_ci`, paired deltas (`forced_needle_only - natural`, `forced_evidence_plus_neutral - replaced_miss`), and Turn 12 interpretation flag: `presentation_interference` (`>= 5 pp` advantage of isolated/neutral evidence over competing context at fixed K) vs `reader_limitation` (forced complete evidence alone still poor).

### Verification Tests (`tests/v4/w5/test_w5_t9a.py`)
Test thoroughly using `--model-path tiny --bge-path tiny` and synthetic temp NoLiMa/KU fixtures:
1. `run_t9a_sparse.py` dry-run & full CPU end-to-end run over ALL arms (`S0..S9`, `D0_halo16`, `D0_nohalo`, `D0_halo16_shuf`, `D0_nohalo_shuf`, `D1`) with `--skip-reader` and with reader, checking JSON finiteness, `S6` stop-rule fields, `D1` union check, `S8` pre-filter derangement, `D` replay manifest hash equality, and zero reader cue leakage.
2. `run_t9a_diagnostics.py --mode halo` runs end-to-end on synthetic tiny panel, checks `neighbor_only_capture`, `center_score`, and `16K/64K × centered/split × halo 0/16` coverage.
3. `run_t9a_diagnostics.py --mode reader_bottleneck` runs end-to-end on a manifest produced by `run_t9a_sparse.py`, verifies all 4 conditions (`natural`, `replaced_miss`, `forced_needle_only`, `forced_evidence_plus_neutral`) and equal `K=16` coordinates where required.

Run: `pytest tests/v4/w5/test_w5_t9a.py -q` and confirm all pass before finishing.
Do NOT commit or push.
