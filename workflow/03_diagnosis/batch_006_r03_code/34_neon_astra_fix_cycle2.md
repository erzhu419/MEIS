# Neon Surgical Fix Harness (Cycle 2 — Final Polish on `kvbind_eval_gates.py` & `test_kvbind.py`)

Respond strictly in English.

## 1. Mission
Close all 4 remaining findings (`P0-01`, `P0-02`, `P1-02`, `P1-06`) from `workflow/03_diagnosis/batch_006_r03_code/34_codex_tierL_reaudit_report.md` so the independent Tier-L re-audit returns `PASS_P0_ZERO`.

## 2. STRICT File Whitelist
Modify **ONLY** these 2 files (ZERO edits to `kvbind_router.py`, `kvbind_runner.py`, or any other file in the repo; all 5 frozen files MUST keep their exact SHA-256 hashes):
1. `remapkv/regime2/kvbind_eval_gates.py`
2. `remapkv/tests/test_kvbind.py`

## 3. Exact Surgical Fixes in `remapkv/regime2/kvbind_eval_gates.py`

1. **Close P0-01 (Confirmation manifest integrity & non-duplication)**:
   - In `_load_confirmation` AND `build_confirmation_manifest`:
     - Enforce **strict cross-seed uniqueness** across all 5 Stage D seeds (`91..95`): all 5 `train_manifest_sha256`, all 5 `shared_init_sha256`, all 5 `copy_reader_sha256`, AND for each arm all 5 final checkpoint `sha256` and `file_sha256` MUST be mutually distinct (`len(set(...)) == 5`). Reject duplicated seed inventories immediately!
     - Bind audit authorization to the actual audit text: in `build_confirmation_manifest`, read `audit_report_path`, verify its SHA-256 matches `audit_report_sha256`, verify `"PASS_P0_ZERO"` appears in its text AND `"FAIL_P0_FOUND"` does NOT appear as a verdict (reject any report containing `"FAIL_P0_FOUND"`), and store `audit_verdict_verified_in_report: True` (verified in `_load_confirmation` too — and if `audit_report_path` exists locally on disk when `_load_confirmation` runs, re-verify its SHA-256 and text!).
     - In `evaluate("stageD", ...)` (and `_integrity("stageD", ...)`): make verified `confirmation_manifest` **REQUIRED** for authoritative Stage D gates to pass (if `confirmation_manifest is None`, record `confirmation_manifest_verified: False` so D1/D2/D3 FAIL cleanly rather than passing without confirmation!).
     - Also in `_load_confirmation`: if `confirmation` records per-seed `ckpt_dir` paths (optional or stored by `build_confirmation_manifest`) and all 5 `ckpt_dir` paths exist on the local filesystem, verify each seed's on-disk `train_manifest.json` SHA-256 matches `confirmation["seeds"][str(seed)]["train_manifest_sha256"]`! (Keep it graceful when evaluating a single-seed shard on a remote worker node where the other 4 seed dirs are not mounted locally — only verify dirs that exist locally, while always checking the current seed's full weights in `_check_confirmation`.)

2. **Close P0-02 (Training provenance, cache seeds, and live generator hash)**:
   - In `_integrity`:
     - Verify `report["cache"]["seed"] == random.Random(ns["cache"]).getrandbits(63)` and `report["validation_cache"]["seed"] == random.Random(ns["validation"]).getrandbits(63)`.
     - Verify `report["cache_key"]["generator_sha256"]` equals the live SHA-256 of `stage0a_benchmark.py` bytes + `nope_router_runner.py` bytes.
     - Verify `a4_wy` `train` history learning rates match the exact warmup+cosine schedule (`lr_factor(step - 1) * lr` within `1e-9`) and `lambda_sparse` matches `_sparse_weight(step)` within `1e-9` for every step `1..steps`!

3. **Close P1-02 (Complete fresh-answer disjointness & remote-page upper bounds)**:
   - In `_pair(row, n_remote)`:
     - Require `fresh_answer_ids[0] != fresh_answer_ids[1]` AND BOTH `fresh_answer_ids[0]` and `fresh_answer_ids[1]` MUST be disjoint from ALL THREE original answers `{tuple(answer_ids[0]), tuple(answer_ids[1]), tuple(unrelated_answer_ids)}`!
     - Compute `n_remote` from `seq_len` and `report["reader_settings"]` (`page_size = rs["page_size"]`, `local_window = rs["local_window"]`, `n_remote = (seq_len - local_window + page_size - 1) // page_size`; note at 4K Qwen `(4096-512+63)//64 = 56`, at 16K Qwen `(16384-512+63)//64 = 248`, at 512 tiny `(512-64+31)//32 = 14` or whatever `reader_settings` specifies — and cross-check `page_size == 64` and `local_window == 512` in `_integrity` for production Stage C/D!).
     - Enforce `0 < p < n_remote` and `p not in excluded_pages` for ALL `gold_pages`, `unrelated_gold_page`, `p_nat`, `p_zero`, `p_swap`, `p_unrel`, `p_fresh_rerouted`, and all `p_U_cuts[cut]` values, AND `0 < e < n_remote` for all `excluded_pages`!
   - In `_crossed(row, n_remote)`:
     - Enforce `0 < p < n_remote` and `p not in excluded_pages` for ALL `gold_pages` and `p_nat` across all 4 worlds, AND `0 < e < n_remote` for all `excluded_pages`!

4. **Close P1-06 (Tight clamp tolerance, complete telemetry & reader reconciliation)**:
   - Tighten `a2_gdn_clamp_init` check to:
     - `arm_record.get("decay_override") == "init_bias"` (and `"one"` for `a2_gdn_clamp_one`),
     - `sig95 = 1.0 / (1.0 + math.exp(-9.5))` (`0.9999251537724895`),
     - `abs(gamma["mean"] - sig95) < 1e-5`, `gamma["max"] < 1.0 - 1e-5`, `gamma["max"] - gamma["min"] < 1e-5` (strictly separating `init_bias` from `gamma=1`!).
   - Require complete `gdn_decay_telemetry` on `a2_gdn` (both `final` AND `best` when `best` is evaluated!), `a2_gdn_clamp_one`, and `a2_gdn_clamp_init`:
     - `gamma` must contain all 9 finite keys `("q05", "q25", "q50", "q75", "q95", "mean", "min", "max", "sat_one_frac")` in `[0, 1]` with monotonic quantiles `min <= q05 <= q25 <= q50 <= q75 <= q95 <= max`;
     - Every required interval (`init_to_query`, `directive_to_query`, `filler_post_dir`, plus `upd1_to_upd2` on crossed) must have all 7 keys `("n", "mean", "median", "q10", "q90", "min", "max")` for both `D` (`>= 0`) and `R` (`in [0, 1]`), with mathematical consistency `math.exp(-D["max"]) <= R["min"] + 1e-6` and `R["max"] <= math.exp(-D["min"]) + 1e-6` and `abs(R["median"] - math.exp(-D["median"])) <= 1e-5`!
   - Reconcile `reader_diagnostics[label]` summaries directly against `reader_diagnostics[label]["requests"]`:
     - Validate every request entry has valid `gold_page` (`0 < gold_page < n_remote`), 4 `digit_probs` in `[0, 1]`, `forced_gold_exact` bool matching `generated_ids == answer_ids`, `first_wrong_digit`, and required margin fields;
     - Recompute and `_match` overall `n`, `errors`, `forced_gold_accuracy`, `first_wrong_digit`, `mean_digit_probs`, `mean_digit4_margin_vs_*`, AND at `"16k"` recompute and `_match` `page_108["<108"]` and `page_108[">=108"]`!

## 4. Tests & Verification
1. Update/extend `remapkv/tests/test_kvbind.py` to test every single closure above (duplicated seed 91->92..95 rejected, contradictory `FAIL_P0_FOUND` audit report rejected, `lr=0` / `cache.seed=0` / wrong `generator_sha256` rejected, swapped fresh answer & page 9999 rejected, `gamma=1` masquerading as `init_bias` rejected, contradictory `D=10, R=0.2` & count-only `page_108` rejected, Stage D without confirmation manifest rejected).
2. Run `pytest -v remapkv/tests/test_kvbind.py` (ALL green!) and `pytest -q remapkv/tests/test_gate0_math.py remapkv/tests/test_nope_router.py` (102/102 green!).
3. Verify `git diff --name-only -- remapkv` is empty and all 5 frozen file SHA-256 match!
