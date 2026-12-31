# Codex Harness Prompt — Wave 4 Stage 1: Contracts Foundation (`hegelkv/v4/w4/contracts.py`)

Respond strictly in **English**.

## Goal
Implement the shared immutable contracts, cryptographic/audit hashing helpers, wrapper stripping, payload-blind R6 syntax masking, bounded geometry layout engine (including equal-total-slack seam placebos), and Wave 4 NoLiMa / LongMemEval-KU dataset panel helpers under `hegelkv/v4/w4/`.

Reference specification: `workflow/03_meis_v4/w3/attachments/MEIS_v4_Wave4_dispatch.md` (Section "Contracts and isolation").

## Strict File Whitelist (DO NOT modify anything else!)
Create ONLY these 3 files:
1. `hegelkv/v4/w4/__init__.py`
2. `hegelkv/v4/w4/contracts.py`
3. `tests/v4/w4/test_w4_contracts.py`

**FORBIDDEN**:
- Do NOT touch ANY file outside those 3 paths.
- Do NOT modify `remapkv/`, `paper*/`, `phase*/`, `hegelkv/v4/w3/`, or any frozen file (`hegelkv/{interface.py,__init__.py,modules/,quotient/,sota_bench/,executor.py,train_eval.py,r6_qwen_adapter.py}`).
- Reuse read-only helpers from `hegelkv/sota_bench/datasets.py` and `hegelkv/v4/w3/contracts.py` cleanly without editing them.

## Exact Requirements

### 1. `hegelkv/v4/w4/contracts.py`
1. **Immutable audit schemas & helpers**:
   - `W4ByteAccounting` (frozen dataclass): `token_id_bytes`, `posting_bytes`, `dense_index_bytes`, `scout_adapter_bytes`, `authorized_state_bytes`, `packed_kv_bytes`, `pinned_donor_bytes`, `h2d_bytes`, `workspace_bytes`, `host_ram_bytes`, `peak_device_bytes`, plus `total_persistent_index_bytes` property (`posting_bytes + dense_index_bytes + scout_adapter_bytes`).
   - `W4TimingStats` (frozen dataclass): `ingest_ms`, `route_ms`, `expand_ms`, `rerank_ms`, `h2d_ms`, `replay_ms`, `warm_ttft_ms`, `cold_ttft_ms`, `decode_8tok_ms`, `decode_32tok_ms`, `itl_ms`, `donor_build_ms`.
   - `W4TraceRecord` (frozen dataclass): `run_id`, `software_ref`, `tokenizer_digest`, `encoder_digest`, `seed`, `gpu_model`, `gpu_uuid`, `dtype`, `max_pos`, `prompt_hash`, `suite`, `cohort_id`, `pair_id`, `world`, `branch`, `status`, `effective_k`, `ranked_proposal_ids`, `physical_read_ids`, `survivor_hash`, `route_hash_rope_indep`, `write_layout_hash`, `read_layout_hash`, `prefix_hash`, `question_hash`, `state_lineage`, `bytes` (`W4ByteAccounting`), `timings` (`W4TimingStats`), `metrics` (`dict` or mapping of JSON-safe finite values), plus `to_dict()` enforcing `assert_finite_json`.
   - Hashing & metadata helpers:
     - `hash_int_seq(values)` (reuse from `hegelkv.v4.w3.contracts`).
     - `assert_finite_json(obj, path="$")` (reuse from `hegelkv.v4.w3.contracts`).
     - `survivor_hash(indices: Sequence[int]) -> str`: deterministic SHA-256 of sorted unique physical survivor indices.
     - `paired_route_hash_rope_independent(ranked_page_ids, physical_read_ids, survivor_indices) -> str`: RoPE-independent hash of selected pages + read IDs + survivors (identical across `D/X64/Y64/Gsafe/C/Y/placebos`).
     - `prompt_hash(text_or_ids) -> str`
     - `software_ref(repo_root=None) -> dict[str, Any]` (git commit SHA + dirty flag safely, returning `"unknown"` if git unavailable).
     - `file_or_dir_digest(path: str | Path) -> str` (fast deterministic SHA-256 over relative filenames + file sizes + content hashes; skips `__pycache__`; returns `"missing"` if absent rather than crashing in unit tests).
     - `gpu_identity(device=None) -> dict[str, str]` (returns `gpu_model` and `gpu_uuid`, safely `"cpu"` / `"none"` on CPU).
     - `assert_paired_geometry_inputs(ref: Mapping[str, Any], cand: Mapping[str, Any]) -> None`: fail-closed check asserting identical `prefix_hash`, `question_hash`, `survivor_hash`, and `route_hash_rope_indep` for any claimed geometry contrast.
2. **Wrapper stripping (for new retrieval arms ONLY; never modifies reader inputs)**:
   - `strip_prompt_wrappers(text: str, suite: str) -> str`: strips fixed prompt wrappers for `"nolima"`, `"longmemeval_ku"`, `"r6"`/`"r6_retained"`/`"r6_evicted"` (e.g., `"You will answer a question based on the following book snippet:"`, `"Use the information provided in the book snippet..."`, `"Return only the final answer..."`, `"<|im_start|>..."`, `"Question (as of ...):"`, `"Provide only the concise, most up-to-date answer..."`, `"Answer:"`). Returns stripped string without losing substantive content tokens.
3. **Payload-blind R6 syntax masking**:
   - `normalize_r6_payloads(token_ids: Sequence[int], tokenizer, *, placeholder: str = " [CODE]", page_size: int = 64) -> list[int]`:
     - **ZERO access to `payload_positions`, `gold_pages`, or ground-truth metadata!**
     - Scans the decoded public text (or cross-page sliding text) strictly via public syntax matching 4-digit vault record codes (specifically patterns like `-> 1234` or standalone 4-digit code slots in record entries, across page boundaries). Also make sure the returned list preserves the EXACT length `len(token_ids)` by padding/truncating placeholder token IDs cleanly OR document and offer `mask_r6_public_text(text: str)` + exact token-span replacement preserving `len(token_ids)` so every page boundary `j // page_size` remains aligned!
     - Let's enforce **exact length preservation** (`len(out) == len(token_ids)`): encode `placeholder_tok` as a single fixed public token ID (e.g. from encoding `"0000"` or `" "`/`"CODE"` — actually prefer a single non-digit token ID resolved deterministically from `tokenizer`, e.g., first token of `tokenizer.encode(" CODE", add_special_tokens=False)` so NO digit `"4"` ever survives in a masked slot!). Verify on `remapkv.regime2.stage0a_benchmark.TinyTokenizer` AND fast/offset HuggingFace tokenizers cleanly.
     - Must also handle cases where a 4-digit code spans 4 single-digit tokens `[d1, d2, d3, d4]` (as in Qwen2.5 & TinyTokenizer) AND cases where a record line spans a 64-token page boundary!
     - **Critical invariant**: Applying `normalize_r6_payloads` to two archives that differ ONLY by permuting the 4-digit vault codes MUST return **identical token ID lists** (`out_a == out_b`), with zero surviving digit-`4` tokens in any matched vault record payload slot!
4. **Bounded geometry layout + equal-total-slack placebos**:
   - `bounded_layout_positions(indices, next_position, *, write_gap_cap, read_gap_cap, sink_end, tail_start, placebo=None) -> tuple[list[int], int, list[int], int, dict[str, Any]]`:
     - Returns `(write_positions, q_write, read_positions, q_read, meta)`.
     - Supports `placebo in (None, "all_gap_after_sink", "all_gap_before_tail")`.
     - When `placebo is None`: uses `gap_positions` from `hegelkv.v4.w3.contracts` for write (`write_gap_cap`) and read (`read_gap_cap`).
     - When `placebo` is `"all_gap_after_sink"` or `"all_gap_before_tail"`: requires finite non-negative `write_gap_cap` (and/or `read_gap_cap`); computes the **exact total omitted-gap expansion** produced by `gap_positions(indices, next_position, cap)` (`total_slack = q_ref - len(indices)`), then places ALL `total_slack` skipped positions either:
       - immediately after the sink run (before the first survivor index `>= sink_end`, or right after index `sink_end - 1`), OR
       - immediately before the tail run (before the first survivor index `>= tail_start`, or before `next_position` if no tail survivors exist).
     - Guarantees `q_placebo == q_ref` (exact equal total positional span!) and records `meta["total_slack_write"]`, `meta["total_slack_read"]`, `meta["distinct_from_true_seam"]`.
     - Also provide `resolve_gsafe_cap(indices, next_position, n_online, max_pos=32768, hard_cap=64) -> int` using `safe_gap_cap`.
     - Fails closed (`ValueError`) on non-strictly-increasing `indices`, negative caps, or `indices[-1] >= next_position`.
5. **Wave 4 dataset panels & answer-blind KU packing policies** (building on `hegelkv.sota_bench.datasets` without modifying it):
   - `load_nolima_w4_panel(nolima_dir, tokenizer, *, split, seq_len=16384, n_items=100, seed=42, page_size=64, prompt_mode="raw")`:
     - `split="dev_w3"`: exact parity with `datasets.load_nolima_items(..., seq_len=seq_len, n_items=n_items, seed=seed, page_size=page_size, prompt_mode=prompt_mode)`. Tag `split_kind="dev_w3"`.
     - `split="fresh_confirm"`: tries to construct `n_items` tuples whose `(exp_id, kind, test_id)` are disjoint from the W3 dev 100 tuples, holding out unseen experiment families/books when feasible; if families/books are exhausted (e.g., `needle_set.json` has fewer families), draws disjoint `(exp_id, kind, test_id, book_idx, depth)` placements and explicitly sets `split_kind="placement_replication"` (never claiming a semantic holdout if families overlapped!). Returns `list[W4NoLiMaItem]` or `(items, panel_meta)` where `panel_meta` records `split_kind`, `overlapping_exp_ids`, `overlapping_books`, `overlapping_tuples`.
     - `split="stress_64k"`: same balanced sampling at `seq_len=65536` (`n_items` default 100).
   - `load_ku_w4_items(data_path, tokenizer, *, seq_len, policy, max_items=None, page_size=64, local_window=512, prompt_mode="raw")`:
     - `policy="oldest_first"`: chronological answer-blind oldest-first packing (matching Wave 3 `chronological_blind`: drop gold metadata before packing, pack oldest sessions up to `seq_len - 128`, then compute post-hoc `evidence_cohort` in `{"complete", "partial", "absent"}`).
     - `policy="newest_complete_chronological"`: answer-blind newest complete sessions that fit `seq_len - 128`, then restore them into chronological order before encoding/indexing, then compute post-hoc `evidence_cohort` (`"complete"`, `"partial"`, `"absent"`).
     - `policy="full_authorized_history"`: complete chronological history with NO truncation (ignores `seq_len` truncation; records actual token length), `evidence_cohort="complete"` (unless a row has no evidence).
     - Returns `list[W4KUItem]` (wrapping `LongMemEvalItem` fields + `policy`, `evidence_cohort`, `total_sessions`, `kept_sessions`, `total_evidence_sessions`, `kept_evidence_sessions`, `full_history_tokens`).
     - Also export `load_ku_fixed_pack_items(...)` delegating directly to `datasets.load_longmemeval_ku_items` for continuity.

### 2. `tests/v4/w4/test_w4_contracts.py`
Comprehensive CPU-only pytest suite covering:
- `W4TraceRecord`, `W4ByteAccounting`, `W4TimingStats`, `assert_finite_json` rejection of NaN/Inf.
- `paired_route_hash_rope_independent` invariance & `assert_paired_geometry_inputs` fail-closed mismatches.
- `strip_prompt_wrappers` across NoLiMa, KU, and R6 samples.
- `normalize_r6_payloads`: using `remapkv.regime2.stage0a_benchmark.TinyTokenizer` + `make_pair`, prove exact length preservation, zero surviving `"4"` tokens in vault payload slots, cross-page boundary match, AND **exact identity across 3 independent random payload permutations** without passing `payload_positions`.
- `bounded_layout_positions`: `D=(0,0)` zero-gap equivalence, `X64=(64,0)`, `Y64=(0,64)`, `Gsafe=(64,64)`, `C=(None,None)`, `Y=(0,None)`, exact total positional span equality for `all_gap_after_sink` and `all_gap_before_tail`, `distinct_from_true_seam`, and fail-closed errors.
- `load_nolima_w4_panel` (synthetic tiny needle_set + rand_book fixture in `tmp_path`) testing `dev_w3`, `fresh_confirm` (disjoint tuple + honest `split_kind`), and `stress_64k`.
- `load_ku_w4_items` (synthetic tiny LongMemEval JSON in `tmp_path`) testing all 3 policies (`oldest_first`, `newest_complete_chronological`, `full_authorized_history`) and exact `evidence_cohort` tagging (`complete`/`partial`/`absent`).

## Verification
Run:
`pytest -q tests/v4/w4/test_w4_contracts.py`
`git status --short` (confirm ONLY the 3 whitelisted files were added).
Summarize what you implemented, test results, and any caveats in your final response.
