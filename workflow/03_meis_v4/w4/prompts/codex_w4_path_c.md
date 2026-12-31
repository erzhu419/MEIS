# Codex Harness Prompt — Wave 4 Worker 5: Path C Bounded Geometry, Seam Placebos & Isolated Serving Harness

Respond strictly in **English**.

## Goal
Implement:
1. `hegelkv/v4/w4/layout.py`: bounded geometry factorial (`D`, `X64`, `Y64`, `Gsafe`), physical references (`C`, `Y`), and equal-total-slack seam placebos (`all_gap_after_sink`, `all_gap_before_tail`) on frozen W3 IDF routes, with fail-closed `paired_route_hash_rope_independent` checks and stratification metadata.
2. `hegelkv/v4/w4/perf.py`: `LocalBlockRepresentativeRouter` (InfLLM-style local-block adaptation: 4K segments, four 64-token subblock means per 256 tokens from frozen Qwen layer 2, cosine to local final question representation, charging full index cost) + isolated timing/byte/amortization helpers (`Q in {1, 8, 32}`).
3. `hegelkv/v4/w4/run_path_c.py`: fresh-process single-arm serving runner (`--arm <SINGLE_ARM>`) AND bounded geometry runner (`--mode {geometry,serving,suffix_donor}`), implementing 5 untimed global warmups, 3 repetitions on 32 locked timing prompts (8 prompts / 1 rep for 262K `sink_heavy_hitter_eviction`), separate natural-EOS quality pass, pooled request-level p50/p95 cold & warm TTFT and 32-token latency, real shared-archive multi-query `Q in {1, 8, 32}`, and optional 3B `suffix_18` (`fresh`, `full_context_donor`, `4k_segment_donor`).
4. `tests/v4/w4/test_w4_path_c.py`: CPU unit tests.

Reference specification: `workflow/03_meis_v4/w3/attachments/MEIS_v4_Wave4_dispatch.md` (Section "C • Layout and serving").

## Strict File Whitelist (DO NOT modify anything else!)
Create ONLY:
1. `hegelkv/v4/w4/layout.py`
2. `hegelkv/v4/w4/perf.py`
3. `hegelkv/v4/w4/run_path_c.py`
4. `tests/v4/w4/test_w4_path_c.py`

**FORBIDDEN**: Do NOT touch `hegelkv/v4/w4/contracts.py`, `hegelkv/v4/w3/`, `remapkv/`, `paper*/`, `phase*/`, or any frozen file. Reuse read-only helpers from `hegelkv/v4/w3/runtime.py` and `hegelkv/v4/w4/contracts.py`.

## Exact Requirements

### 1. `hegelkv/v4/w4/layout.py`
- `GEOMETRY_ARMS = ("D", "X64", "Y64", "Gsafe", "C", "Y", "Gsafe_gap_after_sink", "Gsafe_gap_before_tail")`
- `build_geometry_layout(indices, next_position, arm, *, sink_end=64, tail_start=None, n_online=64, max_pos=32768, hard_cap=64)`:
  - Uses `bounded_layout_positions` & `resolve_gsafe_cap` from `hegelkv.v4.w4.contracts`.
  - Computes exact write/read positions, `q_write`, `q_read`, `write_layout_hash`, `read_layout_hash`, `survivor_hash`, `route_hash_rope_indep`, and `meta` (`total_slack_write`, `total_slack_read`, `distinct_from_true_seam`, `n_runs`, `n_gaps`).
  - Zero-gap equivalence (`D` == `(0,0)`), mixed RoPE write/read rephasing via `rotate_keys_delta` (reusing `hegelkv.v4.track2_recompress.rotate_keys_delta`).
- `compute_stratification(selected_pages, gold_page, directive_page, stale_page, prefix_len, page_size=64)`:
  - Returns `joint_coverage`, `n_runs`, `fragments_per_session`, `distractor_pages`, `final_support_distance`.
- `run_geometry_arm_pair_check(ref_row, cand_row)`: calls `assert_paired_geometry_inputs` fail-closed.

### 2. `hegelkv/v4/w4/perf.py`
- `LocalBlockRepresentativeRouter` (clearly labeled `"local_block_layer2_adapt"` — never claiming official InfLLM parity!):
  - Processes prefix in 4K segments through frozen Qwen layers `0..layer_idx` (`layer_idx=2` default, 1-indexed layer 2 -> layers `0, 1`).
  - Splits every 256-token block into four 64-token subblock means (or 1 representative vector per 64-token page averaged within 256-token block, matching spec: *"four 64-token subblock means per 256 tokens pooled from frozen layer 2"*).
  - Scores eligible pages by cosine similarity to the local final question representation from the same layer 2.
  - Records exact `index_bytes`, `ingest_ms`, `route_ms`, and `encoder_digest`.
- `pooled_percentiles(values: Sequence[float]) -> dict[str, float]`: computes true pooled request-level `p50`, `p95`, `mean`, `min`, `max`, `n` (never median of per-item percentiles!). Note: when `n < 16` (e.g., 8-prompt 262K heavy-hitter), sets `p95: None` and `p95_suppressed: True` ("no p95 claim").
- `amortized_latency_ms(ingest_ms, per_query_ms_list, q_values=(1, 8, 32)) -> dict[str, float]`.
- `sample_host_ram_bytes() -> int` (reads `/proc/self/status` `VmHWM`/`VmRSS`).

### 3. `hegelkv/v4/w4/run_path_c.py`
- **Fresh-process single-arm isolation**: `--mode serving` requires EXACTLY ONE `--arm` per invocation (`native_full_kv`, `legacy_snapkv`, `legacy_quest_hiertree`, `sink_heavy_hitter_eviction`, `local_block_layer2_adapt`, `idf_D`, `idf_Gsafe`, `semantic_Gsafe`, `b_static_packed`) so NO baseline closure or VRAM leaks across arms!
- `--mode geometry`: runs frozen W3 IDF routes across `GEOMETRY_ARMS` on R6-retained (`seed=511`, `128` pairs @ 16K & 64K), saving immutable route manifest JSON + paired-hash verification + stratification fields.
- `--mode suffix_donor`: optional 3B `layer_boundary=18` comparison (`fresh`, `full_context_donor`, `4k_segment_donor`) with donor build + transfer byte/time accounting at `Q=1, 8, 32`.
- Timing protocol: `--warmup 5 --repetitions 3 --timing-prompts 32` (auto-capped to `--timing-prompts 8 --repetitions 1` with `p95_suppressed=True` when arm is `sink_heavy_hitter_eviction` and `length >= 262144`). Separate natural-EOS quality pass vs fixed 32-token timing pass.
- Supports `--suite {r6_retained,nolima,longmemeval_ku}`, `--ku-policy`, `--eval-len`, `--eval-pairs`, `--model-path` (or `tiny`), `--bge-path`, `--seed 511`, `--dtype`, `--device`, `--output-json`, `--dry-run`.
- Always records `gpu_model`, `gpu_uuid`, `software_ref`, `W4ByteAccounting` (incl. `host_ram_bytes`, `peak_device_bytes`, `pinned_donor_bytes`, `h2d_bytes`, `packed_kv_bytes`, `posting_bytes`, `dense_index_bytes`), and verifies `assert_finite_json`.

### 4. `tests/v4/w4/test_w4_path_c.py`
Test:
- `build_geometry_layout`: `D` zero-gap, `X64`/`Y64`/`Gsafe` span equality with BOTH `Gsafe_gap_after_sink` and `Gsafe_gap_before_tail`, `distinct_from_true_seam`, identical `route_hash_rope_indep`, fail-closed mismatch detection.
- `LocalBlockRepresentativeRouter` on tiny mock model: charges index bytes, ignores excluded spans, returns K distinct eligible pages.
- `pooled_percentiles` (incl. `p95_suppressed` for `n=8`) and `amortized_latency_ms` (`Q=1,8,32`).
- `run_path_c.py --dry-run` for all 3 modes (`geometry`, `serving`, `suffix_donor`).

## Verification
Run: `pytest -q tests/v4/w4/test_w4_path_c.py`
Check `git status --short` (ONLY the 4 whitelisted files).
