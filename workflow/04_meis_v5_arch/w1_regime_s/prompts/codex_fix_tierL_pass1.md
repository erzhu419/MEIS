# Codex Surgical Repair Harness — Tier-L Pass 1 (`L1-01..L1-07`) + Parquet LM Data Staging

**Language Policy**: Write all code, comments, tests, and your final report strictly in **English**.

**Role**: Fix ALL 7 findings (`L1-01`..`L1-07`) from `workflow/04_meis_v5_arch/w1_regime_s/reports/tierL_pass1_report.md` AND switch `meis_v5/stage_lm_data.py` from `datasets` (missing on target nodes) to direct `huggingface_hub` + `pyarrow.parquet` streaming (already installed on all GPU nodes!).

## File Whitelist (STRICT)
- `meis_v5/arms.py`
- `meis_v5/backbone.py` (only if strictly needed for structured query isolation)
- `meis_v5/stage_lm_data.py`
- `meis_v5/data_mix.py`
- `meis_v5/train_regime_s.py`
- `meis_v5/eval_regime_s.py`
- `meis_v5/aggregate_regime_s.py`
- `meis_v5/benchmarks/__init__.py`
- `meis_v5/benchmarks/f1_binding.py`
- `meis_v5/benchmarks/f2_interference.py`
- `meis_v5/benchmarks/f3_atms_revision.py`
- `tests/v5/*.py`

Do NOT edit `meis_v5/config.py`, `meis_v5/contracts.py`, `remapkv/`, `hegelkv/`, `paper*/`, `phase*/`, or `workflow/`.

## Exact Fixes Required (Verify Every Single One!)

1. **`L1-01` (P0 — Structured Memory Payload Bypass)**:
   - In `meis_v5/arms.py`: For ALL 5 memory-reader arms (`c1_sparse`, `c1_diff`, `c2_fixed`, `direct_ptr`, `c4_rtr`), whenever `sample.memory is not None`, **STRICTLY isolate the query segment (`pos >= memory.query_start_idx`) from ALL prefix tokens (`pos < memory.query_start_idx`)** across BOTH the lower chunk encoder AND upper SWA layers (treat `isolate_query_segment=True` effectively on memory-reader arms whenever `sample.memory is not None`! Use `doc_ids` reset or `query_start_idx` masking so query/answer logits at `pos >= query_start_idx` can NEVER attend to `pos < query_start_idx` serialized payloads in `input_ids`, including on standard F1, F2, and 100% revoked F3 histories!).
   - Keep sequence-only baselines (`full_causal`, `swa_256`, `local4_swa12`) reading `input_ids` normally EXCEPT when `memory.isolate_query_segment=True` (strict isolated F1); keep `c3_loglinear` reading strictly through its ordered affine state.
   - Ensure on `F2 (M1..M7)`, `c1_sparse` and `c1_diff` act as competing-pool cross-attention readers (attending up to `16` eligible records in the reader), while `direct_ptr`, `c2_fixed`, and `c4_rtr` enforce hard scope restriction (`payload_budget=1`, or `2` when requested; `16` ONLY under `ablation="force_k16"`).
   - **Required Tests** in `tests/v5/test_backbone_and_causality.py`: on **real generated `F2 (M6)` AND `F3` (including 100% revoked F3)** samples, verify that mutating competing/revoked payloads in **BOTH `sample.input_ids` AND `sample.memory.records`** yields **exact `0.0`** logit difference at `pos >= query_start_idx` on `c4_rtr`!

2. **`L1-02` (P0 — Equal Header Inspection Budget `16 == 16 == 16`)**:
   - In `meis_v5/benchmarks/f1_binding.py`: Ensure BOTH standard F1 AND isolated F1 provide **at least `8` eligible binding headers** (1 active + 7 distractors) AND **`16` eligible terminal records** (`>= 24` records total; keep isolated F1's `N=16, A=16, k=1` and exact analytical ceiling `31/256 = 0.12109375` intact!).
   - In `meis_v5/arms.py`: Enforce exact **access-time** header inspection caps so fine header encodings/projections/validity scores are computed **ONLY** on inspected candidates (NOT on the whole directory before pruning!):
     - `direct_ptr`: inspects **exactly `16` headers** in 1 shot (`inspected_headers_total == 16`). If more than `16` eligible records exist, pre-select `16` via coarse deterministic/lightweight directory order (or fixed cap of `16` terminals/bindings) before computing fine header projections/scores.
     - `c2_fixed`: Pass 1 inspects **exactly `16` headers** (`S_0` size `== 16`), Pass 2 reranks strictly inside `S_0` (`inspected_headers_pass2_new == 0`, `inspected_headers_total == 16`).
     - `c4_rtr`: Pass 1 inspects **exactly `8` binding headers** (`inspected_headers_pass1 == 8`), Pass 2 issues fresh conditional address `q_2` into a **coarse-bucketed terminal directory** (e.g., partition eligible terminal records into buckets of size `8` by a lightweight coarse summary key derived from `Enc_addr` or deterministic hash/bucket centroids; pick the single best bucket of `8` using `q_2`, then compute fine header/validity projections ONLY on those `8` terminal headers!) so `inspected_headers_pass1 == 8`, `inspected_headers_pass2 == 8`, `inspected_headers_total == 16`.
       - *Critical training-gradient note*: During training, ensure the coarse bucket selection still receives clean dense path supervision (e.g., `bucket_prob` over buckets * `terminal_prob` within chosen bucket, or include the bucket-routing logit in `route_loss` cleanly) so `c4_rtr` learns to route Pass 2 to the right bucket of `8` AND keeps `inspected_headers_total == 16` at inference! (Wait: also ensure **zero** oracle label peeking into bucket selection!)
   - Record `inspected_headers_pass1`, `inspected_headers_pass2`, and `inspected_headers_total` in `ForwardOutput.extras`, and assert **`c4 == c2 == direct_ptr == 16`** on generated standard F1 AND isolated F1 samples in `tests/v5/test_backbone_and_causality.py`!
   - Also check `tests/v5/test_benchmarks_and_anti_shortcut.py` passes with `>= 8` binding headers + `16` terminals on standard & isolated F1.

3. **`L1-03` (P1 — Fixed Held-Out Eval Seed)**:
   - Pin `EVAL_BENCHMARK_SEED = 202601` inside `meis_v5/eval_regime_s.py` for ALL held-out F1/F2/F3 generation across training seeds (`501`, `502`, ...).
   - In `meis_v5/aggregate_regime_s.py`: pair contrasts strictly on matched `(seed, family_id)` (reporting per-seed `501`, `502` AND pooled paired CIs over matched world families — NEVER averaging unrelated worlds!).

4. **`L1-04` (P1 — Physical Chunk Boundary Offset for Gate G2)**:
   - In `meis_v5/data_mix.py` and `meis_v5/benchmarks/__init__.py`: compute `boundary_pos = torch.arange(seq_len).unsqueeze(0) % chunk_size` (exact physical encoder chunk offset where `chunk_local` resets!), keeping document-relative positions in a separate metadata field if useful. Update unit test in `tests/v5/test_benchmarks_and_anti_shortcut.py`.

5. **`L1-05` (P1 — Retrieval-Controlled F2 Panel)**:
   - In `meis_v5/eval_regime_s.py`: execute and report **BOTH** `f2_interference` (end-to-end) AND `f2_interference_controlled` (retrieval-controlled: authorized evidence guaranteed inside the presented candidate set via `ablation="oracle_route"` or guaranteed inclusion, isolating pure reader interference `M1..M7`!).
   - In `meis_v5/aggregate_regime_s.py`: report BOTH panels cleanly in the scoreboard Markdown & summary JSON.

6. **`L1-06` (P1 — Decoupled Cosine LR Horizon)**:
   - In `meis_v5/train_regime_s.py`: add `--lr-total-updates` (defaulting to `--updates`, or `512` when `--hot-canary` is set!). Cosine LR decay uses `lr_total_updates` independently of `--updates` early stopping. Test in `tests/v5/test_train_eval_smoke.py` that a 96-update run with `--lr-total-updates 512` uses the exact same LR at step 96 as a 512-update run!

7. **`L1-07` (P1 — Isolate Diagnostic Canaries & Forecast Registered Budget)**:
   - In `meis_v5/train_regime_s.py`: when `--hot-canary` is set, write `canary_<arm>_s<seed>.json` with `"is_diagnostic_canary": True`, `"planned_total_updates": lr_total_updates`, and `"projected_full_gpu_h"` computed from `final_32_tokens_per_sec` (`planned_total_updates * global_tokens_per_update / (final_32_tokens_per_sec * 3600)`).
   - In `meis_v5/aggregate_regime_s.py`: strictly exclude any JSON with `is_diagnostic_canary == True` from primary `G0–G7` graduation gates and compute `G6` forecast against the registered training budget (`planned_total_updates`).

8. **`stage_lm_data.py` — Zero `datasets` Dependency (`huggingface_hub` + `pyarrow.parquet`)**:
   - Replace `from datasets import load_dataset` completely with `huggingface_hub` (`HfApi`, `hf_hub_download`) + `pyarrow.parquet.ParquetFile` (both already installed on `jtl110gpu`, `jtl110gpu2`, `jtl311linux`!).
   - Real sources:
     - `HuggingFaceFW/fineweb-edu`: list parquet files under `sample/10BT/` (`repo_type="dataset"`), download shards sequentially into a temp cache dir (cleaning up raw parquet after `.bin` encoding to save disk on `jtl110gpu`!), stream row groups reading `"text"` (and `"id"`/`"url"` for document ID) until collecting `train_tokens` (`34M`) + document-disjoint `val_tokens` (`2M`).
     - `Salesforce/wikitext`: download `wikitext-103-raw-v1/validation-*.parquet` (`repo_type="dataset"`), stream `"text"` rows via `_wiki_articles`.
   - Preserve `HF_ENDPOINT=https://hf-mirror.com` automatic fallback (via `os.execve`), train-only `V=16384` byte-level BPE tokenizer pinned at `SPECIAL_TOKENS` `0..7`, SHA-256 `dataset_manifest.json`, `--skip-existing`, and **ZERO silent fallback to synthetic/random dummy text**.
   - Keep `stage_from_documents` signature backward compatible so existing unit tests pass untouched (plus add a tiny parquet-helper unit test using `pyarrow`).

## Verification Command (Run Locally / via `scheduleurm` — Report Exact Output)
Run `python3 -m pytest -W error -p no:anyio -v tests/v5/` (prefer `scheduleurm` on `node005` / `jtl311linux` using `/home/erzhu419/.venvs/scheduleurm-torch-bench/bin/python` or existing `conda_envs/scomp-mainline-py310-20261017/bin/python` if running CPU tests!).
Report exact modified files, exact pytest output, and confirm zero edits outside the whitelist.
