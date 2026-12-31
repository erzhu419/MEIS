You are Codex (`gpt-6.3-astra @ ultra`) implementing **MEIS v4 Wave 5 — Worker B3 (`run_t9c_bright.py` & `aggregate_wave5.py`)**.
Respond in concise **English**.

### Repository & Worktree
- Working directory: `/home/erzhu419/mine_code/MEIS/.meis_v4_wt`
- Base commit: `4bf76e5` (branch `meis-v4-deep-exploration`)
- Read and build directly on the Wave 5A modules (DO NOT modify them):
  - `hegelkv/v4/w5/contracts.py`
  - `hegelkv/v4/w5/postings.py` (`CorpusPageBM25Store`, `Wave5PostingStore`)
  - `hegelkv/v4/w5/gate.py` (`colocation_gate`, `extract_word_page_contributions`)
  - `hegelkv/v4/w5/expand.py` (`Wave5AssociativeExpander`, `compute_full_vocab_lift`, `build_pre_filter_derangement`, `NullLogitCache`)
  - `hegelkv/v4/w5/panels.py` (`BRIGHT_DOMAINS`, `BRIGHT_PINNED_REV`, `load_bright_domain`, `tokenize_bright_corpus`)
- Read-only references:
  - `workflow/03_meis_v4/w4/attachments/MEIS_v4_Wave5_dispatch.md` (Sections 2, 3, 4)
  - `workflow/03_meis_v4/w4/aggregate_wave4.py`

### Strict File Whitelist (ONLY create/edit these files)
1. `hegelkv/v4/w5/run_t9c_bright.py`
2. `workflow/03_meis_v4/w5/aggregate_wave5.py`
3. `tests/v4/w5/test_w5_t9c_agg.py`

### Hard Boundaries
- **DO NOT** modify any file outside the whitelist (zero edits to `w3/`, `w4/`, `w5/` Wave A modules, `remapkv/`, `paper*/`, `w4/aggregate_wave4.py`).
- **Retrieval transfer only on BRIGHT**: original queries only, opaque document IDs, NO reasoning, NO gold metadata during retrieval, NO test-set examples, NO online tuning, NO scored retries!
- **Stream ONE BRIGHT domain at a time** and release memory (`del store; gc.collect()`) before loading the next domain.
- **Keep page-level (`S2`, `S3`, `S6`, `S8`) and ordinary document-level (`doc_bm25`) baselines clearly separated!**

### Exact Requirements

#### 1. `hegelkv/v4/w5/run_t9c_bright.py`
CLI entry point: `python -m hegelkv.v4.w5.run_t9c_bright`.
- Flags: `--bright-dir` (default `/home/erzhu419/datasets/bright_se`), `--domains` (default all 7 `BRIGHT_DOMAINS`), `--model-path` (local Qwen dir or `tiny`), `--arms` (default `doc_bm25 S2 S3 S6 S8`), `--page-size 64`, `--seed 611`, `--dtype bf16`, `--device auto`, `--top-k 100`, `--max-docs` (optional smoke cap for tests ONLY — never set in full run!), `--max-queries` (optional smoke cap for tests ONLY), `--output-json`, `--dry-run`, `--overwrite`.
- Per domain (streaming 1 domain at a time):
  1. `load_bright_domain(bright_dir, domain)` -> detached `(documents, queries, eval_labels, meta)`.
  2. Tokenize corpus once with the pinned tokenizer (`tokenize_bright_corpus`), build `CorpusPageBM25Store.from_documents(...)` ONCE per domain! Record `index_build_ms`, `page_posting_bytes`, `doc_posting_bytes`, `n_docs`, `n_pages`, `n_queries`.
  3. **NO full-index Python sort per query!** Use `CorpusPageBM25Store.score_pages_sparse(...)`, `rank_docs_from_pages(..., excluded_ids=q.excluded_ids, top_k=args.top_k)`, and `rank_docs_bm25(..., excluded_ids=q.excluded_ids, top_k=args.top_k)`.
  4. For each query (original `q.query` ONLY!):
     - `doc_bm25`: ordinary document-level BM25 (content-only normalized query tokens).
     - `S2`: page-level BM25 aggregated by max page score per doc (opaque-ID tiebreak).
     - **Gate for S6/S8**: compute sparse word-to-page contributions on touched pages via `CorpusPageBM25Store` (mapping normalized non-stopword query words -> `{page_idx: contrib}`) and run `colocation_gate(..., seed=args.seed, n_trials=31)` over `eligible_pages` (note: for huge BRIGHT corpora with `M` up to ~200K pages, run cyclic shift efficiently over sparse touched pages mod `M` — `shifted_max` still uses `SHA-256` offset mod `M` strictly on sparse hits!).
     - `S3`: original A7-style expansion-combined RRF (`k=60`) over page-level `S2` ranking and expansion-only `E_w4` page-level BM25 ranking (using `QueryAssociativeExpander` W4 top-256 lift capped at 12 terms).
     - `S6`: strong branch takes `S2` page scores directly; weak branch computes `E2` (full-vocab lift E1 top-24 + 2-step 4-continuation E2 top-32) over the corpus vocabulary (positive archive token IDs in `store`), computes `E2` page-level weighted sparse BM25, combines `E2(p)/max(E2) + 0.15 * L(p)/max(L)` (fallback to `L` if `E2` empty), then aggregates doc score by max page score!
     - `S8`: deranged other-query pre-filter expansion logits (`build_pre_filter_derangement` across queries within the domain — keep logits strictly bounded or cache compactly per query only until S8 finishes, then free!) re-filtered on the domain vocab, preserving the query's own `L` and gate decision!
  5. **Detached post-retrieval scoring** using `eval_labels.gold_ids[q.query_id]` (binary relevance `nDCG@10` on `0..1` scale, plus `Hit@16` = any gold doc in top-16, plus literal-overlap metric between query content words and gold docs so `low_literal_overlap_quartile` can be computed post-hoc!).
  6. Compute per-domain summary + paired within-domain `S6 - S2`, `S6 - S3`, `S6 - doc_bm25`, `S6 - S8` bootstrap CIs (`10,000` draws, `seed=611`).
  7. Free domain store & temporary logits before moving to the next domain!
- Overall macro summary across domains:
  - Macro-domain `nDCG@10` (`0..1` scale) for every arm.
  - Primary contrast `S6 - S2`: macro delta, paired within-domain question bootstrap 95% lower bound (`10,000` resamples, `seed=611`), positive domain count (`/7`), `S6 - S3` macro delta, `S6 - doc_bm25` macro delta.
  - Predeclared BRIGHT transfer gate:
    - `s6_vs_s2_macro_ge_002`: delta `>= 0.02`
    - `s6_vs_s2_ci_lo_gt_0`: bootstrap 95% CI lower bound `> 0`
    - `positive_domains_ge_5`: `>= 5/7` positive domains
    - `s6_vs_s3_loss_le_001`: `S6 - S3 >= -0.01`
    - `s6_vs_doc_bm25_loss_le_001`: `S6 - doc_bm25 >= -0.01`
  - **Efficiency note**: Remember BRIGHT corpora have ~50K–121K docs (`~200K` pages total per domain). On a single query, `score_pages_sparse` touches only pages containing query terms (fast in pure Python!), and `doc_bm25` uses the doc inverted index directly. For `compute_full_vocab_lift` on CPU/GPU, vectorize cleanly over Qwen's ~152K vocab using PyTorch (`torch.nonzero` / topk after masking to corpus vocab tensor!). Do NOT run pure-Python loops over 152K vocab tokens per query — precompute boolean/index mask of corpus vocab tokens and normalize term variants efficiently!

#### 2. `workflow/03_meis_v4/w5/aggregate_wave5.py`
Zero-model reducer CLI: `python workflow/03_meis_v4/w5/aggregate_wave5.py --results-dir <dir> --out-md <md> --out-json <json>`.
Reads all available Wave 5 JSON outputs (gracefully marking missing tracks as `PENDING` instead of crashing so it works after Wave 5.1 AND after Wave 5.2!), validates finite JSON, checks no unexpected errors, and evaluates **ALL Turn 12 gates** with `10,000` bootstrap resamples (`seed=611`):
1. **Track 9A — Dev screen stop-rules** (`s6_pool@64 >= 0.60`, `hit@16 >= 0.45`, `D1` union eligibility `>= 75%` and `+10 pp` over `E2`).
2. **Track 9A — NoLiMa 200-item placement replication (`1.5B`) & 3B crossover**:
   - `hit@64 >= 150/200`, `hit@16 >= 120/200`, `full_needle_coverage@16 >= 100/200`, `contains_ci >= 20/200`
   - `S6 - S8 >= +10 pp`, `S6 - S3 >= +5 pp`, positive hit lift over `S3` in `>= 4/5` base families
   - `S6 - S5` second-step marginal test (`>= +5 pp` pool or final hit AND `<= 1 pp` answer loss)
   - Descriptive `S6 - SnapKV` with paired bootstrap & family-cluster/leave-one-family-out CIs + book sensitivity!
3. **Track 9A — KU 4 policies** (`78` IDs):
   - Strict net `ans_substr` improvement vs `S0` on each target policy (`newest_16k`, `newest_64k`, `full`), no worse than `S2` by `> 2` questions on any, `token_f1` loss `<= 0.01` vs `S0`, positive 95% lower bound on equally weighted within-question average across target policies, `>= +1/78` on `fixed_pack` (`<= -3` blocks default deployment!).
4. **Track 9A — Halo falsifier & Reader bottleneck** summary tables + attribution flags.
5. **Track 9A — Sparse serving latency gate**: median 16K `ingest_ms <= 160`, batch-1 `route_ms <= 33` (weak and strong quantiles separate!).
6. **Track 9B — `B3_K1_Gsafe` serving quality & cold speed gates** (`16K`, `64K`, `262K` retained & evicted):
   - Quality: `100%` link, `0` payload-dependent routes, `>= 99%` world exact, `>= 98%` both worlds per live positive cell, `<= 1%` stale, `0` stateless both-world, `<= 5%` swapped live exact. Exact binomial Clopper-Pearson intervals per length (explicitly noting 64/64 does NOT prove population 99%!).
   - Speed: `16K` true cold `p50 < 180 ms`, `p95 < 220 ms`, `>= 3×` TTFT and `>= 1.5×` cold 32-tok speedup vs `native_full_kv`. `64K/262K`: `< 180 ms` cold goal separately + `< 180 ms` warm `p50`. Clearly mark `cold_speed_floor_exceeded` when applicable!
7. **Track 9B — `M1–M5` minimal-reconstruction causal falsifier**:
   - All 4 predeclared contrasts (`K1>K2`, `K2>neutral`, `neutral>competing`, `masked>competing`) with both-world exact deltas, paired 95% CIs, exact two-sided McNemar, Holm-adjusted p-values, error taxonomy (`designated_stale`, `other_displayed_code`, `unseen_code`, `malformed`).
8. **Track 9B — Multi-project shared archives (`64K`/`262K`) & 128-query abstention panel**:
   - `0` unauthorized resolves, `>= 98%` exact on supported multi-project queries, cluster bootstrap by archive, abstention breakdown by category, `Q=1/8/32` amortized latencies.
9. **Track 9C — BRIGHT StackExchange 7-domain transfer**:
   - All 5 transfer gates + per-domain `nDCG@10`, `Hit@16`, `low_literal_overlap_quartile`.
10. Outputs BOTH a clean structured Markdown scoreboard (`--out-md`) AND machine-readable JSON (`--out-json`).

### Verification Tests (`tests/v4/w5/test_w5_t9c_agg.py`)
Write thorough unit tests covering:
1. `run_t9c_bright.py` end-to-end on a synthetic 2-domain BRIGHT parquet fixture with `--model-path tiny --device cpu` (verifies `doc_bm25`, `S2`, `S3`, `S6`, `S8` all run, `excluded_ids` honored, `nDCG@10` in `[0, 1]`, `Hit@16` exact, `low_literal_overlap_quartile` computed, memory streaming releases domain cleanly, zero gold metadata leaks into retrieval!).
2. `aggregate_wave5.py` handles partial Wave 5.1 results cleanly (marking missing 5.2 tracks `PENDING`), AND passes on a complete synthetic fixture verifying every single Turn 12 gate decision (both `PASS` and `FAIL` branches, Holm adjustment, cluster bootstrap, binomial intervals).

Run: `pytest tests/v4/w5/test_w5_t9c_agg.py -q` and confirm all pass before finishing.
Do NOT commit or push.
