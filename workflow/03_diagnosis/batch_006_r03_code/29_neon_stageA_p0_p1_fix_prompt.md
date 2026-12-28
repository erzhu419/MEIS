# Neon Surgical Harness Contract — Stage A Audit Closure (`P0-01` + `P1-01..P1-07`)

Please respond strictly in **English**.

Fix ALL 1 P0 and 7 P1 findings from `workflow/03_diagnosis/batch_006_r03_code/28_codex_stageA_tierL_audit.md` cleanly in ONE pass.

## Strict File Whitelist (DO NOT TOUCH ANY FROZEN FILES)
Only edit:
1. `remapkv/regime2/nope_router.py`
2. `remapkv/regime2/nope_router_runner.py`
3. `remapkv/tests/test_nope_router.py`

Verify frozen SHA-256 hashes remain untouched (`core.py`, `phase2_benchmark.py`, `rope_adapter.py`, `stage0a_benchmark.py`, `stage0a_runner.py`).

## Exact Required Fixes

1. **`P0-01` (R2 Crossed-Update Shortcut in `nope_router_runner.py`)**:
   - In `make_crossed_quartet`, replace `rejected = (3 * i, 3 * i)` with `rejected = (3 * i + 2, 3 * i + 1)` so both non-initial candidates exchange approved/rejected roles between counterfactual worlds (neither candidate ever appears in the initial bindings!).
   - Add an adversarial regression test in `test_nope_router.py` proving that ignoring directive entity names and verb polarity yields strictly ambiguous (`<= 50%`, never `100%`) assignment on R2 quartets!

2. **`P1-01` (FP32 Correlated-Key GDN Parity in `nope_router.py`)**:
   - In `exact_gdn_chunk_wy` (and `exact_gdn_sequential_ref` comparison), compute `log_d`, `D_tot`, `s_i`, the WY call (or Gram accumulation `G_out`), and decay scaling in **FP64 internally** (casting outputs back to `M_prev.dtype`), OR compute `D_tot / s_i / G_out` in FP64 so even on the worst-case correlated unit-key counterexample (`D=C=64, k_t=v_t=e_0, M_0=0, G_0=64 e_0 e_0^T, alpha=0.9, d=sigmoid(9.5), max_frob_norm=16, loss=M[0,0]+G[0,0]`), FP32 max abs error satisfies `M < 1e-5`, `G < 1e-5`, and `decay_grad < 1e-4` on BOTH CPU and CUDA!
   - Add that exact correlated-key regression test to `test_nope_router.py` (CPU & CUDA).

3. **`P1-02` (Informative Prediction Exchange Reporting in `nope_router_runner.py`)**:
   - Keep unconditional `pred_exchange_rate` (asserting `== 1.0`), AND additionally export `informative_pairs` (count of pairs where natural `ctrl` and `rev` predictions differ) and `pred_exchange_rate_informative` (exchange rate restricted to informative pairs, `None` if `informative_pairs == 0`) for route, frozen_gen, and copy_gen! Add unit test covering vacuous identical predictions (`informative_pairs == 0`).

4. **`P1-03` (R2 Page-Granular Common-Future Isolation Documentation & Metadata)**:
   - Keep exact page-granular common-future isolation for R2 (matching `prefill_evicted_pair` in `rope_adapter.py`, where hidden states are bitwise identical everywhere outside the two excluded directive pages) and explicitly tag `"crossed_isolation_granularity": "page_granular_outside_excluded_directive_pages"` in the JSON report & docstring so no overclaim of intra-page post-directive token equality is made.

5. **`P1-04` (Separate Per-World Unrelated Preservation Metrics)**:
   - Export `route_unrelated_ctrl` and `route_unrelated_rev` (and similarly `frozen_gen_unrelated_ctrl/rev`, `copy_gen_unrelated_ctrl/rev`, plus per-world `unrelated_ctrl/rev` in validation logs!) alongside the pooled `unrelated` mean so Stage B's `>= 70%` **in each world** gate is directly verifiable! Add unit test verifying an asymmetric `100% ctrl / 40% rev` example reports `1.0`, `0.4`, and `0.7` separately.

6. **`P1-05` (Training Presentation-Order SHA-256 Hash)**:
   - Compute and export `"presentation_order_sha256"` over the exact ordered list of `(step, cache_index)` draws executed during training, and verify in `test_nope_router.py` that identical seeds yield identical hashes while different seeds yield different hashes.

7. **`P1-06` (Validation CE & Per-Arm Wall-Clock Accounting)**:
   - In every 250-step validation entry, log `val_ce` (combined 50/50 target+unrelated CE), `val_target_ce`, `val_unrelated_ce`, `val_target_paired`, `val_unrelated_ctrl`, `val_unrelated_rev`, `val_joint4`!
   - For every arm, log explicit `train_sec`, `eval_4k_sec`, `eval_16k_sec`, `eval_crossed_sec`, `eval_legacy_sec`, and `total_arm_sec`!

8. **`P1-07` (Evaluate Same Trained Checkpoints on Legacy & 16K Crossed Panels)**:
   - Add opt-in `--eval-legacy` flag (default False): evaluates the **exact same trained checkpoint** (without retraining or changing copy calibration!) on the legacy `stage0a_benchmark` panel and logs under `eval_4k_legacy`!
   - When BOTH `--crossed-eval` AND `--eval-16k-pairs > 0` are set, also evaluate the **exact same trained checkpoint** on 16K crossed quartets (`--crossed-16k-pairs`, defaulting to `min(crossed_pairs, eval_16k_pairs)`) and log under `eval_16k_crossed`!

## Verification
1. Run `pytest -q remapkv/tests/test_nope_router.py remapkv/tests/test_gate0_math.py` (CPU & CUDA) — **100% PASS**.
2. Verify frozen hashes (`core.py`, `phase2_benchmark.py`, `rope_adapter.py`, `stage0a_benchmark.py`, `stage0a_runner.py`) unchanged and `git status --short` shows ONLY the 3 whitelisted files as new/modified under `remapkv/`.
3. Run offline `tiny` CLI smoke with `--check-prompt-oracle --protocol exchangeable --eval-legacy --crossed-eval --arms c0_static,query_blind,a2_gdn,a4_innov` verifying all new fields (`presentation_order_sha256`, `val_ce`, `train_sec`, `route_unrelated_ctrl/rev`, `informative_pairs`, `eval_4k_legacy`, `crossed_isolation_granularity`) parse cleanly.
