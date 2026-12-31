# MEIS v4 Wave 3 · Worker `w3_serve` (`runtime.py` + `run_t7.py`)

Please work and respond strictly in **English**.

## Mission
Implement Wave 3 Track 7D (Integrated 64K–256K Serving Runtime: Path A Raw Archive Reconstruction + Path B Warm Hybrid KV Replay + Baselines + Answer-Blind KU Packer) and the unified Track 7 runner CLI (`run_t7.py`).

Read `workflow/03_meis_v4/attachments/MEIS_v4_wave3_dispatch.md` (§7.1–§7.3) and `hegelkv/v4/w3/contracts.py`. Also inspect (read-only!) `hegelkv/v4/track2_triton_offload.py`, `hegelkv/v4/track2_recompress.py`, and `hegelkv/sota_bench/datasets.py` for exact existing interfaces.

## Exclusive File Ownership (DO NOT edit any other files!)
Create ONLY:
1. `hegelkv/v4/w3/runtime.py`
2. `hegelkv/v4/w3/run_t7.py`
3. `hegelkv/tests/test_w3_serve_runtime.py`
4. `workflow/03_meis_v4/w3/report_serve_runtime.md`

## Hard Boundaries
- ZERO edits to `remapkv/`, `paper*/`, `phase*/`, `hegelkv/{interface.py,__init__.py,modules/,quotient/,sota_bench/,executor.py,train_eval.py,r6_qwen_adapter.py}`, existing `hegelkv/v4/*.py`, or `hegelkv/v4/w3/{__init__.py,contracts.py}`.
- Verify `git diff --name-only 744ff24 -- remapkv paper* phase* hegelkv/interface.py hegelkv/__init__.py hegelkv/modules hegelkv/quotient hegelkv/sota_bench hegelkv/executor.py hegelkv/train_eval.py hegelkv/r6_qwen_adapter.py` is empty before committing.
- Never fabricate/mock benchmarks or silently drop/truncate failed/OOM rows in real runs.

## Exact Requirements

### 1. `hegelkv/v4/w3/runtime.py`
- **Path A (`RawArchiveStore`)**: keeps `int32` token IDs (1 MiB @ 262K!), visible spans, prefix version, causal summary index, and optional authorized causal update state. Gathers surviving tokens once, applies bounded `Gsafe` / `C` / `D` / `X` coordinates (`<= 32768`), runs dense causal refill, and decodes on GPU without ever prefilling the full 256K archive with the reader! Tracks exact memory bytes (`token_id_bytes`, `index_bytes`, `workspace_bytes`).
- **Path B (`WarmHybridKVStore`)**: versioned GPU page cache + pinned-memory coalesced H2D page gather (when CUDA available; CPU contiguous fallback for tests), keyed by `Layout.cache_key(model_id, layer_boundary)`, supporting dense causal refill + optional Track 2B `triton_paged_gqa_decode` vs dense packed SDPA sequential decode toggle. Tracks `h2d_bytes`, `cache_hits`, `cache_misses`, `miss_rate`.
- **Answer-Blind Chronological KU Packer (`pack_ku_chronological_blind`)**: packs LongMemEval-KU sessions strictly chronologically up to `max_tokens` with **zero use of gold/evidence annotations**, recording `skipped_question_ids` / `lost_evidence_question_ids` cleanly for post-hoc audit (separate from the legacy evidence-preserving packer!).
- **Comparable Baselines**: clean wrappers/entries for:
  - `native_full_kv` (genuine full prefix — NO truncation!)
  - `retrieved_text_contiguous_prefill` (plain concatenated retrieved text + standard contiguous prefill)
  - `sink_heavy_hitter_eviction` (streaming sink + heavy-hitter budget baseline)
  - `b_static_packed` (packed original donor + one-shot RoPE shift)
- **End-to-End Timing Harness (`benchmark_serving_request`)**: synchronized wall-clock + CUDA events (when CUDA available), randomized arm order, `warmup` runs, `cold_ttft_ms`, `warm_ttft_ms`, `itl_ms`, `total_8tok_ms`, `total_32tok_ms`, `p50`/`p95`, and query amortization calculator for `Q ∈ {1, 8, 32}` queries per archive.

### 2. `hegelkv/v4/w3/run_t7.py`
- Unified CLI supporting `--stage {3.1_crossed, 3.1_diag256, 3.2_replay, 3.2_router, 3.4_serving}` with `--model-path`, `--model-tag`, `--suite`, `--eval-lens`, `--eval-pairs`, `--data-dir`, `--top-k`, `--page-cap`, `--dtype`, `--device`, `--seed`, `--output-json`, `--dry-run`.
- Cleanly imports sibling modules `hegelkv.v4.w3.{layout,replay,vote,scout,budget}` **lazily** inside each stage function. If a sibling module is missing during standalone pre-merge execution, fail loudly with a clear `ImportError` listing which sibling module is required (do NOT install silent fake stubs inside real stages!).
- Outputs strict finite JSON (`assert_finite_json`) with full `Trace`-compatible per-item metadata (`survivor_hash`, `write_layout_hash`, `read_layout_hash`, `prefix_version`, `forced_pages`, `late_layer_union_pages`, `compact_prefix_len`, `max_abs_pos`, `max_rel_pos`, `token_ids`, `timings_ms`, `byte_counts`).
- For `3.1_crossed`: runs the 6 crossed policies (`A`, `B_static`, `C`, `D`, `X`, `Y`) plus optional `G64_G64`, `P_G64` on **identical serialized frozen routes** per item/question (never letting individual arms re-route!).
- For `3.2_router`: compares legacy voting vs R0 GPU voting (verifying exact route parity!), R1 semantic scout, R1 lexical-only control, R2 adaptive coverage controller, and equal-budget shuffled-K control.
- For `3.4_serving`: runs `raw_archive`, `warm_hybrid`, `native_full_kv`, `retrieved_text_contiguous_prefill`, `sink_heavy_hitter_eviction`, `b_static_packed` across specified lengths (`16384, 32768, 65536, 131072, 262144`), gracefully recording `OOM` or `unsupported_pos_limit` as structured status rows instead of crashing the whole sweep!

### 3. Tests (`hegelkv/tests/test_w3_serve_runtime.py`)
Must pass 100% on CPU (standalone before W1/W2 merge!):
- `RawArchiveStore` 262,144-token byte accounting (`int32` IDs == 1,048,576 bytes), version invalidation, `Gsafe` position bounds `<= 32768`, no mutation of archive spans.
- `WarmHybridKVStore` cache hit/miss accounting, version-keyed isolation (changing `prefix_version` or `layout_hash` forces miss!), coalesced contiguous span grouping test.
- `pack_ku_chronological_blind` strictly ignores answer/evidence metadata (verified by mutating evidence flags and asserting byte-identical packed IDs!).
- `run_t7.py --help` and argument parsing for all 5 stages + JSON finite validation + graceful missing-sibling error check + `amortize_queries` math test.
- Tiny CPU end-to-end test of `sink_heavy_hitter_eviction` and `retrieved_text_contiguous_prefill` + `benchmark_serving_request`.

## Completion
1. Run `python3 -m pytest -q hegelkv/tests/test_w3_serve_runtime.py` and confirm 100% PASS.
2. Verify protected paths `0 diff vs 744ff24`.
3. Write concise English summary to `workflow/03_meis_v4/w3/report_serve_runtime.md`.
4. Commit all owned files on your branch `w3/serve-runtime` (do NOT merge or push).
