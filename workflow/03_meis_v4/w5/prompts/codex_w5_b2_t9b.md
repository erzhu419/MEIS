You are Codex (`gpt-6.3-astra @ ultra`) implementing **MEIS v4 Wave 5 — Worker B2 (`run_t9b_serving.py`)**.
Respond in concise **English**.

### Repository & Worktree
- Working directory: `/home/erzhu419/mine_code/MEIS/.meis_v4_wt`
- Base commit: `4bf76e5` (branch `meis-v4-deep-exploration`)
- Read and build directly on the Wave 5A modules (DO NOT modify them):
  - `hegelkv/v4/w5/contracts.py`
  - `hegelkv/v4/w5/binding.py`
  - `hegelkv/v4/w5/fixture_r6_w5.py`
  - `hegelkv/v4/w5/postings.py`
- Read-only references:
  - `workflow/03_meis_v4/w4/attachments/MEIS_v4_Wave5_dispatch.md` (Section 3)
  - `hegelkv/v4/w4/run_path_b.py`
  - `hegelkv/v4/w4/run_path_c.py`
  - `hegelkv/v4/w3/runtime.py`

### Strict File Whitelist (ONLY create/edit these files)
1. `hegelkv/v4/w5/run_t9b_serving.py`
2. `tests/v4/w5/test_w5_t9b.py`

### Hard Boundaries
- **DO NOT** modify any file outside the whitelist (zero edits to `w3/`, `w4/`, `w5/` Wave A modules, `remapkv/`, `paper*/`).
- **One serving arm per process** in `--mode serving` (fresh subprocess per arm when comparing latency; single exclusive GPU UUID).
- **TRUE cold timing MUST start BEFORE raw text tokenization** (no hidden donor, capture, offset scan, or index precomputation outside cold timer!). Also report `warm_ttft_ms` (after archive + typed state exist) and `pretokenized_ttft_ms` separately!
- **Pre-abort cold speed check**: if tokenization-plus-archive floor alone reaches `>= 180 ms` on the locked median panel, record `cold_speed_floor_exceeded: true` explicitly (still report actual complete baseline timing and finish quality!).
- **Zero gold/directive leakage** into `FastPublicBindingIndex`.

### Exact Requirements (`hegelkv/v4/w5/run_t9b_serving.py`)
CLI entry point: `python -m hegelkv.v4.w5.run_t9b_serving`.

Three modes (`--mode serving | intervention | shared_multiproject`):

#### 1. `--mode serving` (Path C isolated single-arm true serving + quality)
Supported `--arm`:
- `B3_K1_Gsafe` (fixed primary!)
- `B3_K1_D`
- `B3_K16_Gsafe` (original B3 K16: linked + directive + masked IDF fill)
- `masked_idf_K16_Gsafe` (`B1_masked_idf` K=16)
- `shuffled_binding_K1_Gsafe` (`B4` shuffled D, K=1)
- `native_full_kv` (supported lengths, e.g. 16K)
- `erased_state_K1_Gsafe` (for `--evicted` live-evicted pairs)
- `swapped_state_K1_Gsafe` (for `--evicted` live-evicted pairs)

Requirements:
- Default `--seed 611` (fresh independent pairs disjoint from W4 `511`!).
- Supports `--eval-len` (`16384`, `65536`, `262144`), `--num-records` (`32`, `128`, `512`), `--eval-pairs` (default `128` for 16K/64K, `64` for 262K), `--evicted` flag (64 matched live-evicted pairs; only approved typed state may persist; test absence of revoked raw directive text in unapproved storage and charge capture even in evicted serving!).
- **TokenPieceCache** initialization:
  - Record `token_cache_build_ms` and `token_cache_bytes` separately at process startup (one-time per tokenizer, NOT per request).
  - For **true cold** timing on each locked prompt (`--timing-prompts 32`, `--repetitions 3`, `--warmup 5`):
    - Start `t0 = perf_counter()` **BEFORE** `tokenizer.encode(prefix_text)`!
    - Also record `t_tok_end` (tokenization time), `t_ingest_end` (archive + `FastPublicBindingIndex.ingest` time — OR for `native_full_kv`, full KV prefill time!), `t_route_end` (`resolve_typed` + `build_layout`), `t_replay_end` (refill/KV pack), `t_first_tok` (first online token completed via `on_token` callback), `t_8tok`, `t_32tok`.
    - Report:
      - `true_cold_ttft_ms = (t_first_tok - t0) * 1000`
      - `true_cold_32tok_ms = (t_32tok - t0) * 1000`
      - `tokenize_plus_archive_floor_ms = (t_ingest_end - t0) * 1000`
      - `pretokenized_cold_ttft_ms = (t_first_tok - t_tok_end) * 1000`
      - `warm_ttft_ms` (measured on a second query immediately after archive + typed state exist, matching warm definition!)
      - `warm_32tok_ms`
      - `itl_ms`
    - Measure pooled `p50` and `p95` across all `timing_prompts × repetitions` requests (suppress `p95` if `< 16` samples).
    - Compute `cold_speed_floor_exceeded = (median(tokenize_plus_archive_floor_ms) >= 180.0)`.
- **Quality pass (natural EOS, max 12 tokens)**:
  - Runs on all `eval_pairs × 2` worlds (retained or evicted).
  - Checks 3-code-permutation invariance on a deterministic sample (`--perm-checks`, default `min(16, eval_pairs)`) asserting `payload_perm_route_changes == 0` for all B3/binding arms!
  - Uses exact first standalone 4-digit regex matching W4 `run_path_b.py`.
  - Records per-world: `exact_4digit`, `stale_copy`, `error_class` (`correct`, `designated_stale`, `other_displayed_code`, `unseen_code`, `malformed`), `linked_payload_hit`, `active_and_directive_hit`, `link_status`, `abstained`, `effective_k`, `state_bytes`, `posting_bytes`, `packed_kv_bytes`, `host_ram_bytes`, `peak_device_bytes`, `token_cache_bytes`.
  - Pair-level metrics: `both_world_exact`, `world_exact`, `stale_rate`, `exact_binomial_ci` (`exact_clopper_pearson_interval`).
  - Handle unsupported lengths gracefully (e.g., `native_full_kv` at `64K`/`262K` returns `status="unsupported_pos_limit"` without crashing).
  - Keep strict JSON finiteness (`assert_finite_json`) and refuse overwriting existing output unless `--overwrite`.

#### 2. `--mode intervention` (`M1–M5` minimal-reconstruction causal falsifier)
- Runs on first `--eval-pairs` (default `64`) retained pairs at `--eval-len` (`16384` with `num_records=32`, or `262144` with `num_records=512`), `--seed 611`.
- Uses `FastPublicBindingIndex` + `masked_idf` to freeze selection ONCE per world **before** constructing post-selection interventions via `build_minimal_reconstruction_arms(...)`.
- Evaluates all 5 matched arms on the exact same frozen `B3` resolution and `Gsafe` layout:
  - `M1_K1`
  - `M2_K2`
  - `M3_K16_neutral`
  - `M4_K16_competing`
  - `M5_K16_masked_competing`
- Logs per-world: `exact_4digit`, `stale_copy`, `error_class` (`correct`, `designated_stale`, `other_displayed_code`, `unseen_code`, `malformed`), `effective_k`, `page_ids`, `write_layout_hash`, `read_layout_hash`, `prefix_len`.
- Computes the 4 predeclared paired both-world contrasts with `paired_bootstrap_ci` (`10,000` draws, `seed=611`), discordant counts `(b, c)`, `exact_mcnemar_two_sided`, and `holm_adjust`:
  1. `M1_K1` over `M2_K2`
  2. `M2_K2` over `M3_K16_neutral`
  3. `M3_K16_neutral` over `M4_K16_competing`
  4. `M5_K16_masked_competing` over `M4_K16_competing`
- Credited only at `>= +5 pp`, paired 95% lower bound `> 0`, and Holm-adjusted `p < 0.05` (label `16K` as `primary_diagnostic` and `262K` as `directional_replication`).

#### 3. `--mode shared_multiproject` (live shared archives + 128-query negative/abstention panel)
- Supports `--eval-len 65536` (8 archives: 4 at `num_projects=32`, 4 at `num_projects=128`, fixed `vault_count=128`) and `--eval-len 262144` (8 archives: 4 at `num_projects=32`, 4 at `num_projects=512`, fixed `vault_count=512`).
- Uses `make_shared_multiproject_archive(..., seed=611, archive_index=idx)`.
- On each archive:
  - Ingests ONCE with `FastPublicBindingIndex` (timing ingest).
  - Answers all **32 distinct scored current & initial questions** (tracking `Q=1, 8, 32` amortized latency & per-question exact 4-digit accuracy + link status + zero direct vault questions!).
- Also runs the **128-query negative / abstention panel** (`make_abstention_panel(tokenizer, seed=611)`):
  - Enforces `FastPublicBindingIndex.resolve_typed(..., strict_conflict=True)`.
  - Counts `unauthorized_resolves` (target: `0`!), `abstentions` by category (`role_ambiguity`, `duplicate_heading`, `missing`, `revoked`), and verifies typed dispatch contract (`validate_dispatch_decision`).
- Reports cluster bootstrap CIs by `archive_id` (`cluster_bootstrap_ci`, `10,000` draws, `seed=611`).

### Verification Tests (`tests/v4/w5/test_w5_t9b.py`)
Test thoroughly using `--model-path tiny --device cpu`:
1. `--mode serving` works for `B3_K1_Gsafe`, `B3_K1_D`, `B3_K16_Gsafe`, `masked_idf_K16_Gsafe`, `shuffled_binding_K1_Gsafe`, `native_full_kv`, and `--evicted` (`erased_state_K1_Gsafe`, `swapped_state_K1_Gsafe`), verifies true cold timer wraps tokenization, `warm_ttft_ms` recorded, `payload_perm_route_changes == 0`, valid JSON, exact binomial intervals.
2. `--mode intervention` runs `M1..M5`, verifies identical `page_ids` across `M3/M4/M5`, computes all 4 paired contrasts with exact McNemar + Holm adjustment.
3. `--mode shared_multiproject` runs on a small smoke override (`--smoke` or small `--n-archives 2 --eval-len 65536` with tiny tokenizer) AND verifies the 128-query abstention panel produces `unauthorized_resolves == 0`.

Run: `pytest tests/v4/w5/test_w5_t9b.py -q` and confirm all pass before finishing.
Do NOT commit or push.
