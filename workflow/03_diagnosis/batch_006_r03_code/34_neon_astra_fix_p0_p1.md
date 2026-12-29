# Neon Surgical Fix Harness — Resolve Tier-L Audit P0-01, P0-02 & P1-01..P1-06 (`remapkv/regime2/kvbind_*`)

Respond strictly in English.

## 1. Mission
Our independent read-only Tier-L audit (`workflow/03_diagnosis/batch_006_r03_code/34_codex_tierL_audit_report.md`) verified that the router math, P1-01/P1-02 fixes, GPU BF16 memory safety, and all 119 tests pass, and identified **2 P0 findings** and **6 P1 findings** before Stage C launch and Stage D freeze. Resolve ALL 2 P0s and ALL 6 P1s cleanly in ONE surgical pass.

## 2. STRICT File Whitelist & Frozen Invariants
Modify **ONLY** these 4 files (do NOT modify any other file anywhere in the repo; all 5 frozen files MUST keep their exact SHA-256 hashes):
1. `remapkv/regime2/kvbind_router.py`
2. `remapkv/regime2/kvbind_runner.py`
3. `remapkv/regime2/kvbind_eval_gates.py`
4. `remapkv/tests/test_kvbind.py`

## 3. Exact Fixes Required

### Fix P0-01 — Enforce Stage D Freeze Contract for Sealed `test` Evaluation (`kvbind_runner.py` & `kvbind_eval_gates.py`)
1. In `kvbind_runner.py`:
   - **Require `--preset stageD_eval` for EVERY `--split test` run** (fail closed in `_arguments()` if `args.split == "test"` and `args.preset != "stageD_eval"` — completely closing the `--preset custom --split test` bypass!).
   - Add `--confirmation-manifest <Path>` (REQUIRED whenever `args.split == "test"` or `args.preset == "stageD_eval"`).
   - Add a standalone read-only/builder helper command in `kvbind_eval_gates.py` (`--freeze-stageD` or subcommand / function `build_confirmation_manifest(...)`) that builds & validates a frozen `stageD_confirmation_manifest.json` from:
     - the 5 completed Stage D training checkpoint directories (`seeds 91..95`, each containing `train_manifest.json`, `shared_init.pt`, `copy_reader.pt`, and all 7 `arm_<arm>_final.pt` = **35 final checkpoints**), verifying every file SHA-256 and tensor SHA-256, identical `implementation_sha256`, identical `frozen_files_sha256`, identical `model_weight_sha256`, and complete locked `stageD_train` settings;
     - a verified Stage C gate summary JSON whose `gates.stageC.passed is True` (recording its file SHA-256);
     - an independent audit authorization record (e.g. `audit_report_path` + `audit_report_sha256` + `audit_verdict == "PASS_P0_ZERO"`).
   - In `kvbind_runner.py` BEFORE constructing the first `test` document, validate `--confirmation-manifest`:
     - Verify `frozen_files_sha256 == verify_frozen_files()`, `implementation_sha256 == _implementation_sha256()`, `model_weight_sha256 == _model_weight_sha256(args.model_path)`, `stageC_gate_passed is True`, `audit_verdict == "PASS_P0_ZERO"`, ALL 5 seeds `91..95` × 7 primary arms = 35 final checkpoint digests + 5 copy-reader digests are present and valid 64-hex SHAs, AND the current seed's `train_manifest_sha256`, `copy_reader_sha256`, `shared_init_sha256`, and all 7 `arm_<arm>_final` SHAs match the frozen confirmation manifest bit-for-bit!
     - Record `confirmation_manifest_sha256` in the Stage D evaluation report JSON.

### Fix P0-02 — Complete Recipe & Cryptographic Seed-Provenance Verification (`kvbind_eval_gates.py` & `kvbind_runner.py`)
1. In `kvbind_eval_gates.py` (`_integrity` and `_read`):
   - Enforce the **COMPLETE** locked configuration for both `stageC` and `stageD`: every key in `_ROUTER` (`window, d_bind, d_state, n_slots, chunk_size, init_bias, gdn_decay_bias, slot_init_scale, score_mode`), `_RECIPE` (`lr, lr_warmup_steps, lambda_sparse, sparse_warmup_steps, sparse_ramp_steps, anti_extinct, target_alpha_min, anti_flood, target_alpha_max, lambda_qdiv`), `_FULL` (`seq_len, n_cache, train_mix, steps, batch_size, val_pairs, val_crossed, copy_steps`), `preset`, `phase`, `arms`, panel counts, `eval_checkpoints`, `gdn_decay_clamps`, `reader_diagnostics`, `calibrate_length_reader`.
   - Reconcile `settings` against `training_settings` AND verify `cache_key` matches `settings` AND `cache_key_sha256 == _json_sha(cache_key)` AND `model_weight_sha256` is a valid 64-hex SHA matching across all seeds (and matching `confirmation_manifest` in Stage D!).
   - Recompute `phase_namespace_seed(phase, seed, ns)` independently in `kvbind_eval_gates.py` (no model import needed — just standard-lib `hashlib.sha256(f"kvbind_v1/{phase}/{seed}/{ns}".encode())`) and assert:
     - `report["namespace_seeds"]` matches every recomputed namespace seed;
     - Every JSONL row's `seed` matches `random.Random(ns_seed[panel_name]).getrandbits(63)` for `eval_4k`, `crossed_4k`, `eval_16k`, `crossed_16k`;
     - Every pair JSONL row's `rebind_seed` matches the exact sequence drawn from `random.Random(ns_seed[f"rebind/{length}"])` at `row["index"]`!
   - For `stageD`, accept optional `--confirmation-manifest` (and require `confirmation_manifest_sha256` to be a valid 64-hex SHA matching across all 5 seeds; if `--confirmation-manifest` is supplied, verify exact match of all 35 final checkpoints + 5 copy readers + Stage C/audit metadata).

### Fix P1-01 — Comparative Unrelated Preservation in Gate D3 (`kvbind_eval_gates.py`)
- In `_decision` for `Gate D3` superiority:
  - Retain D1 absolute unrelated floors (`>=90%` mean, `>80%` LCB, `>=85%` min-seed) AND add explicit comparative unrelated non-regression against every strongest recurrent leader `arm` at both lengths and both worlds (`route_unrelated_ctrl`, `route_unrelated_rev`): require `paired 95% LCB(a4_wy - arm) > -0.02` (preventing a regression like `-7.8 pp` from passing superiority while allowing benign saturation jitter within 2 pp). Keep `superiority` and `noninferiority` clearly separated as well.

### Fix P1-02 — Independent Experimental Intervention Structure Validation (`kvbind_eval_gates.py`)
- Inside `_pair(row)` and `_crossed(row)` in `kvbind_eval_gates.py`:
  - Validate 4-token answer lengths (`len == 4`) on `answer_ids`, `unrelated_answer_ids`, `fresh_answer_ids`, and all generated token sequences.
  - For pairs: validate `len(excluded_pages) == 1`, `gold_pages[0] != gold_pages[1]`, `answer_ids[0] != answer_ids[1]`, all gold/unrelated pages `> 0` and not in `excluded_pages`, AND `fresh_answer_ids[w] != answer_ids[w]` for both worlds `w in (0, 1)` and `fresh_answer_ids[w] != unrelated_answer_ids` and `fresh_answer_ids[0] != fresh_answer_ids[1]`.
  - For crossed quartets: validate `len(excluded_pages) == 2`, `excluded_pages[0] != excluded_pages[1]`, all gold pages `> 0` and disjoint from `excluded_pages`, AND exact 2×2 intervention topology across the 4 worlds `(0,0), (1,0), (0,1), (1,1)`:
    - `w0[0] != w1[0]`, `w0[1] == w1[1]`
    - `w0[0] == w2[0]`, `w0[1] != w2[1]`
    - `w3[0] == w1[0]`, `w3[1] == w2[1]`
    - `w0[2] == w1[2] == w2[2] == w3[2]` (unchanged E2 gold page & identical E2 answer across all 4 worlds)
    - Within every world, all 3 gold pages are distinct (`len(set(w)) == 3`) and all 3 answer IDs are distinct!

### Fix P1-03 — Paired Identical-Init Additive Control in `stageC_mech` (`kvbind_runner.py`)
- Update `_preset("stageC_mech")` to set `arms=("a4_wy", "a4_additive")` so `a4_wy` and `a4_additive` run head-to-head in the exact same phase, sharing the EXACT bit-identical `shared_init_sha256`, `cache_sha256`, `presentation_order_sha256`, `copy_reader_sha256`, and 4K/16K evaluation documents!

### Fix P1-04 — Safe Exact 64-Bit CPU Quantiles Without `2^24` Limit (`kvbind_runner.py`)
- In `_gamma_stats(tensors)` (and `_distribution(values)`), replace `torch.quantile(...)` with exact sorted order-statistic linear interpolation on 1D sorted CPU float64 tensor using integer indices (`idx = p * (n - 1)`, `lo = int(math.floor(idx))`, `hi = min(n - 1, lo + 1)`, `val = s[lo] + (idx - lo) * (s[hi] - s[lo])`), handling arbitrarily large tensors (`> 2^24` elements) without `RuntimeError: quantile() input tensor is too large`!

### Fix P1-05 — Cryptographic Backbone Weight Identity (`kvbind_runner.py` & `kvbind_eval_gates.py`)
- Add `_model_weight_sha256(model_path)`:
  - If `model_path == "tiny"` or not a dir: return `"tiny"`.
  - If local model directory: compute deterministic SHA-256 over sorted `(rel_name, file_size, hashlib.file_digest(f, "sha256").hexdigest())` for `config.json`, `tokenizer_config.json`, `tokenizer.json`, `model.safetensors.index.json`, and all `*.safetensors` / `pytorch_model*.bin` files (raises if no weight files exist in a production model dir!).
  - Include `model_weight_sha256` inside `_cache_key`, `train_manifest.json`, report JSON, and Stage D `confirmation_manifest.json`, and verify it in `_check_manifest` and `kvbind_eval_gates.py`!

### Fix P1-06 — Validate Diagnostic Completeness & Non-Extinct Gate Activity (`kvbind_eval_gates.py`)
- In `kvbind_eval_gates.py` (`_integrity`):
  - Require `a2_gdn` `decay_history` to cover all 6 prescribed training steps `[50, 250, 500, 750, 1000, 1200]` with valid finite quantiles in `[0, 1]`.
  - Require `gdn_decay_telemetry` on `a2_gdn`, `a2_gdn_clamp_one`, and `a2_gdn_clamp_init` at both 4K & 16K pairs and crossed panels, verifying:
    - required intervals (`init_to_query`, `directive_to_query`, `filler_post_dir`, plus `upd1_to_upd2` on crossed) with `D >= 0` and `0 <= R <= 1`;
    - `a2_gdn_clamp_one` has `gamma.min >= 1.0 - 1e-6` and `gamma.max <= 1.0 + 1e-6`;
    - `a2_gdn_clamp_init` has `abs(gamma.mean - sigmoid(9.5)) < 1e-4` and `gamma.max - gamma.min < 1e-4`.
  - Require `reader_diagnostics` for both `"4k"` and `"16k"` with non-empty `requests` matching the exact deduplicated forced-gold count, valid `mean_digit_probs` of length 4, and `"page_108"` (`<108`, `>=108`) at `"16k"`.
  - Require `a4_wy` to have `len(train) == steps` (all finite `grad_norm`, `loss`, `ce`) AND explicit non-extinction floor: `final.mean_alpha >= 0.0005` AND `eval_4k.mean_alpha >= 0.0005` AND `eval_16k.mean_alpha >= 0.0005`.

### Quick P2 Hardening Included
1. In `kvbind_runner.py`: normalize `--cache-dir None` / `""` to `None`; add `effective_trainable_params` alongside `trainable_params` (excluding `static_q` for non-`c0_static` arms); include `seq_len` inside each `reader_diagnostics[label]` entry; include `decay_floor_hit_frac` (`(gamma < 1e-6)`) inside `_gamma_stats`.
2. In `kvbind_eval_gates.py`: add optional `--strict-exit` flag (exits code 2 if any required gate fails; default exit 0 so callers inspect JSON).

### Tests (`remapkv/tests/test_kvbind.py`)
Keep all 17 existing tests green AND add adversarial tests covering every single fix above:
1. `--preset custom --split test --unlock-sealed-test` is REJECTED (P0-01).
2. `stageD_eval` without `--confirmation-manifest`, or with missing/tampered 35-checkpoint manifest or failed Stage C or non-`PASS_P0_ZERO` audit, is REJECTED (P0-01).
3. Full synthetic multi-seed Stage C (3 seeds) & Stage D (5 seeds) positive acceptance test + adversarial rejections for: altered hyperparameter (`lr`/`d_bind`/`lambda_qdiv`), mismatched/zeroed row seed or `rebind_seed` (P0-02), D3 unrelated regression `-7.8 pp` rejected (P1-01), impossible interventions (unchanged fresh answer or non-2×2 crossed topology) rejected (P1-02), missing decay/reader diagnostics or extinct gate rejected (P1-06).
4. `stageC_mech` preset runs paired `("a4_wy", "a4_additive")` with identical `shared_init_sha256` (P1-03).
5. `_gamma_stats` handles `> 2^24` elements (`17,000,000` elements) cleanly without `RuntimeError` (P1-04).
6. `_model_weight_sha256` detects a single-byte mutation inside a `*.safetensors` file in a mock model dir (P1-05).

## 4. Verification Before Returning
1. Run `pytest -v remapkv/tests/test_kvbind.py` (ALL tests green).
2. Run `pytest -q remapkv/tests/test_gate0_math.py remapkv/tests/test_nope_router.py` (102/102 green).
3. Run `git diff --name-only -- remapkv` (empty!) and `sha256sum` of all 5 frozen files (5/5 exact match!).
4. Report concisely in English.
