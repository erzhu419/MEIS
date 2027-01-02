# Codex Harness Prompt — Worker W2: Real LM Data Staging, F1/F2/F3 Benchmarks, and Streaming Mixer

**Language Policy**: Write all code, comments, tests, and your final report strictly in **English**.

**Role**: Implement real FineWeb-Edu + WikiText-103 data staging (`meis_v5/stage_lm_data.py`), the three Regime S mechanistic falsification suites (`f1_binding.py`, `f2_interference.py`, `f3_atms_revision.py`), the deterministic streaming mixer (`meis_v5/data_mix.py`), and anti-shortcut unit tests (`tests/v5/test_benchmarks_and_anti_shortcut.py`).

## File Whitelist (STRICT — DO NOT EDIT ANYTHING OUTSIDE THIS LIST)
- `meis_v5/stage_lm_data.py` (create)
- `meis_v5/data_mix.py` (create)
- `meis_v5/benchmarks/__init__.py` (create)
- `meis_v5/benchmarks/f1_binding.py` (create)
- `meis_v5/benchmarks/f2_interference.py` (create)
- `meis_v5/benchmarks/f3_atms_revision.py` (create)
- `tests/v5/test_benchmarks_and_anti_shortcut.py` (create)

Do NOT touch `meis_v5/config.py`, `meis_v5/contracts.py`, `remapkv/`, `hegelkv/`, `paper*/`, `phase*/`, or `workflow/`.

## Exact Shared Contracts (Already Committed)
Import from `meis_v5.config` (`SPECIAL_TOKENS`, `SPECIAL_TOKEN_IDS`, `PAD_ID`, `BOS_ID`, `EOS_ID`, `DOC_SEP_ID`, `QUERY_SEP_ID`, `REC_HDR_ID`, `REC_VAL_ID`, `ANS_ID`, `ModelConfig`, `TrainConfig`) and `meis_v5.contracts` (`ATMSGraphSpec`, `StructuredRecord`, `MemoryContext`, `BatchSample`).

## Detailed Implementation Requirements

### 1. `meis_v5/stage_lm_data.py`
CLI script (`python3 -m meis_v5.stage_lm_data --out-dir /home/erzhu419/datasets/meis_v5_lm [--train-tokens 34000000] [--val-tokens 2000000] [--wikitext-tokens 500000] [--vocab-size 16384]`):
- Streams real `HuggingFaceFW/fineweb-edu` (`name="sample-10BT"`, `split="train"`, `streaming=True`) and `Salesforce/wikitext` (`name="wikitext-103-raw-v1"`, `split="validation"`). If `huggingface.co` times out/errors, fall back cleanly to `HF_ENDPOINT=https://hf-mirror.com`.
- **ZERO silent fallback to synthetic/random dummy text!** Fail loudly if real datasets cannot be fetched.
- Holds out a **document-disjoint** validation partition of FineWeb-Edu (hash or deterministic stride of raw documents so zero document IDs overlap train vs val).
- Trains a deterministic byte-level BPE tokenizer (`tokenizers` library, `vocab_size=16384`, `special_tokens=list(SPECIAL_TOKENS)` pinned at exact IDs `0..7`!) **strictly on the FineWeb-Edu training partition**.
- Encodes `fineweb_train.bin`, `fineweb_val.bin`, `wikitext103_val.bin` as compact `uint16` flat arrays (separated by `DOC_SEP_ID` / `EOS_ID`), keeping total size `< 120 MB`!
- Saves `tokenizer.json` and `dataset_manifest.json` with SHA-256 digests, exact token counts, document counts, disjointness check (`overlap == 0`), and source repo/split provenance.
- Idempotent: skips already-verified outputs if `--skip-existing` and SHA-256 matches.

### 2. `meis_v5/benchmarks/f1_binding.py` — Counterbalanced Multi-Hop Binding + Strict Isolated Adaptive-Access Subset
- Deterministic, seed-keyed generator producing `BatchSample` (`kind="f1_binding"`) with **NO explicit `CHECK` text tokens**!
- STRICT header/payload separation:
  - `StructuredRecord.header_token_ids` contains ONLY public structural IDs (scope, entity, relation, epoch, binding_key, link pointer IDs) mapped into safe disjoint token ID range (e.g., `16..511` so it works identically on `ModelConfig.tiny()` `vocab=512` and full `vocab=16384`!).
  - `StructuredRecord.payload_token_ids` contains ONLY protected payload code tokens (e.g., disjoint range `256..495`, 4 tokens per record so exact-match accuracy is nontrivial and random floor is tiny!).
  - **ASSERT** in generator & tests: `set(payload_token_ids) & set(header_token_ids) == set()` for every record (ZERO payload leakage into headers!).
- Full counterbalancing across:
  - physical record position (shuffled across `16` slots),
  - scope identity, binding bit (`0`/`1` exact 50/50),
  - active vs alternate IDs (exact 50/50 role swap — **NO global ID-priority DAG shortcut!**),
  - focal role & display order (exact 50/50),
  - payload vocabulary & update recency.
- **Depth 1 & 2** in train/dev/eval; **Depth 3 & 4** reserved strictly as **extrapolation eval**!
- **Strict Isolated Adaptive-Access Subset** (`make_f1_isolated_access_sample`):
  - Resolver record holds latent binding index `J` uniformly in `{0..N-1}` (`N=16`).
  - `N=16` terminal records hold i.i.d. single-token payload codes from alphabet `A=16`.
  - `isolate_query_segment=True` and `query_start_idx` placed strictly at `<query_sep>` (blocking SWA relay).
  - Analytical simultaneous `k=1` ceiling = `(1/16) + (15/16)*(1/16) = 31/256 = 0.12109375`. Provide helper `simultaneous_access_ceiling(n=16, a=16, k=1) -> float`.
- Disjoint parent family splits: `train` (`family_id` prefix `"f1_tr_"`), `dev` (`128` families `"f1_dv_"`), `eval` (`512` families `"f1_ev_"`). Zero family overlap!

### 3. `meis_v5/benchmarks/f2_interference.py` — `M1–M7` Presentation Interference Suite
- Deterministic generator producing `BatchSample` (`kind="f2_interference"`) across all **7 Turn-1 conditions** (`M1..M7`):
  - `M1`: 1 correct authorized record.
  - `M2`: 2 displayed records (1 correct + 1 competing).
  - `M3`: 16 records, 15 neutral filler (non-code filler payloads).
  - `M4`: 16 records, 15 competing code payloads (same payload syntax/alphabet as target!).
  - `M5`: 16 records, 15 competitors with payload tokens masked to neutral mask token (preserving headers!).
  - `M6`: **Invariance pair** — identical headers & authority graph, replace ALL competitor payload values with fresh distinct codes (`cf_preserves_answer=True`, populates `cf_input_ids` & `cf_memory`!).
  - `M7`: **Responsiveness pair** — preserve exact payload multiset, swap authority binding to a different record (`cf_preserves_answer=False`, target answer flips!).
- Supports `retrieval_controlled=True` (marks exact authorized record in `meta`) vs `end_to_end=True`.
- Strict header/payload separation (zero payload leakage into headers) and disjoint `train` / `dev (128)` / `eval (512)` family IDs.

### 4. `meis_v5/benchmarks/f3_atms_revision.py` — ATMS OR-of-AND Revision Graphs + `C3` Capacity Sweep
- Deterministic generator producing `BatchSample` (`kind="f3_atms"`) covering all required graph families:
  - Chain: `A -> B -> C`
  - Surviving alternative proof 7-step trajectory (`C = (A AND B) OR (D AND E)`): (1) both valid -> supported, (2) revoke `A` -> STILL supported via `D & E`, (3) revoke `D` -> UNSUPPORTED (abstain token!), (4) restore versioned `A` -> supported again!
  - Circular self-support trap: `C = A OR (B AND C)` (when `A` is revoked, `C` MUST become unsupported — NOT self-justify!).
  - Deleted edge, version replacement, conflicting scopes, same-payload-different-authority, and old-interface aliasing witness (`phi_b(h1) == phi_b(h2)` with disjoint decisions).
- **Two evaluation tiers**:
  - `tier="typed"`: supplies exact verified `eligible_mask` from exact ATMS closure.
  - `tier="learned"`: sets `eligible_mask=()` (or all-True public mask) so the model must infer eligibility from the header event stream (`header_token_ids` encodes event type: root/proof/revoke/restore/edge) with ground-truth `is_valid_gt` stored strictly for auxiliary BCE training & evaluation!
- Also provides `make_c3_capacity_sweep(n_records_list, alphabet_size, seed)` for `chi = N * log2(A) / B_state` sweeps (computing exact `info_bits = N * log2(A)`).
- Disjoint `train` / `dev (128)` / `eval (512)` family IDs.

### 5. `meis_v5/data_mix.py`
- `RegimeSDataMixer`: deterministic seeded stream drawing `(50% text, 25% f1_binding, 12.5% f2_interference, 12.5% f3_atms)` at target sequence length `seq_len` (`2048` or `4096` or tiny length).
- Supports BOTH real memory-mapped `uint16` `.bin` arrays (`fineweb_train.bin`, `fineweb_val.bin`, `wikitext103_val.bin`) AND an explicit `allow_synthetic_text_for_unit_test=True` mode (strictly prohibited during real training unless explicitly flagged!).
- Computes `boundary_pos` (`[1, T]`, exact offset `pos % chunk_size` within each document chunk!) so `eval_regime_s.py` reports Gate G2 NLL stratified by `(0-3, 4-7, 8-15, 16-31, 32-63)`.

### 6. `tests/v5/test_benchmarks_and_anti_shortcut.py`
Pytest tests (zero warnings under `pytest -W error`):
1. `test_f1_counterbalance_and_no_dag_shortcut`: Verify exact 50/50 binding bit, display order, active/alt ID roles (graph contains cycles so global topological priority cannot beat ~50%!), zero header/payload token overlap, disjoint splits.
2. `test_f1_isolated_access_ceiling`: Exact analytical ceiling `31/256 == 0.12109375`, `isolate_query_segment=True`, uniform `J` and `Y`.
3. `test_f2_m1_to_m7_invariants`: Verify `M1..M7` structure, `M6` preserves headers & target while swapping competitor payloads, `M7` preserves payload multiset while flipping target.
4. `test_f3_atms_7step_circular_and_tiers`: Verify 100% oracle parity across chain, 7-step survival/revocation/restoration, circular non-self-justification, old-interface aliasing, typed vs learned tier separation, and `chi` bit math.
5. `test_data_mix_proportions_and_boundary_pos`: Verify 50/25/12.5/12.5 empirical mixture, exact `doc_ids`, and `boundary_pos` buckets.
6. `test_stage_lm_data_manifest_helper`: Unit-test tokenizer training + disjoint doc split logic on tiny in-memory strings (no internet required in unit test).

## Verification Command
`python3 -m pytest -W error -v tests/v5/test_benchmarks_and_anti_shortcut.py`
Report exact files created and exact pytest summary.
