# Independent Read-Only Tier-L Forensic Audit — Promoted Regime 2 `CausalKVBind-W16` Production Modules

Respond strictly in English. You are an independent, adversarial **read-only** forensic auditor (`gpt-6.3-astra @ ultra`). Do NOT modify any files.

## Scope
Audit the 4 newly created Regime 2 production files (3,071 lines total) against the Turn-13 `6.3 Astra Pro` `CONDITIONAL GO` contract (`workflow/03_diagnosis/batch_006_r03_code/33_web_turn13_diagnosis.md`) and our harness spec (`workflow/03_diagnosis/batch_006_r03_code/34_neon_astra_harness_promote_kvbind.md`):
1. `remapkv/regime2/kvbind_router.py`
2. `remapkv/regime2/kvbind_runner.py`
3. `remapkv/regime2/kvbind_eval_gates.py`
4. `remapkv/tests/test_kvbind.py`

## Mandatory Audit Checklist (Report Every Concrete P0 / P1 / P2 With Exact File:Line)
1. **Frozen Assets & Zero Collateral Edits**:
   - Verify `git diff --name-only -- remapkv` is empty and all 5 frozen files (`core.py`, `phase2_benchmark.py`, `rope_adapter.py`, `stage0a_benchmark.py`, `stage0a_runner.py`) match their exact expected SHA-256 digests.
2. **Router Mathematical Fidelity (`kvbind_router.py`)**:
   - Exact equivalence of `a4_wy`, `a4_innov`, `a2_gdn`, `query_blind`, `c0_static` to `pilot_causal_kvbind_full.py`.
   - Upgraded `a3_residual`: exact `U_0 = W_addr^T` after `copy_shared_init`, `beta = res_log_beta.exp().clamp(...)` init `1.0`, `z = RMSNorm(pooled)`, `z' = z + beta * RMSNorm(U r)`, `r_A3 = signed_norm(W_addr(RMSNorm(z')))`, strict `zero_state` world invariance, telemetry accuracy.
   - Upgraded `slot_memory`: `K=8`, `s_w = s_r = 8.0` init, independent `[1, 64]` learnable scales, NO `/sqrt(d_state)`, exact chronological EMA semantics, read/write temperature symmetry.
   - `a4_additive`: exact FP64 additive update + chunk-boundary Frobenius projection `16.0`, zero extra params, identical `shared_init_sha256`.
   - `a2_gdn`: `decay_override` (`None`, `"one"`, `"init_bias"`) exactness, forward + gradient equivalence of `decay_override="one"` vs `a4_wy`, detached decay tensor capture without breaking causality or autograd.
   - `state_accounting`: accurate readable vs total state scalar counts for every arm (including `a4_innov`'s `G` support matrix).
3. **Runner Correctness, Anti-Leakage & GPU Production Safety (`kvbind_runner.py`)**:
   - **Sealed `test` protection**: Can `--split test` EVER be reached in `train` / `train_and_eval` mode or without `--unlock-sealed-test` + valid frozen checkpoint SHA verification?
   - **P1-01 & P1-02 fixes**: Is `balanced_routing` computed per-checkpoint inside every pair panel with matching `checkpoint_sha256`? Does `val_crossed=0` work cleanly across training, validation, checkpointing, and eval?
   - **No silent panel-count caps** (verify 16K crossed is NOT silently capped at 32 in Stage D `64` or custom runs!).
   - **Hardened cache key** (model revision, tokenizer, generator, feature-builder hashes, phase, seed, mix, val counts) + safe `--cache-dir None` in-memory path.
   - **Checkpoint persistence & `--resume` safety**: Are `shared_init.pt`, `copy_reader.pt`, `arm_<arm>_final.pt`, `arm_<arm>_best.pt`, `train_manifest.json` saved atomically and verified by tensor SHA before AND after eval? Any edge case when resuming partial arms or adding `a4_additive` later?
   - **GPU memory / dtype / `bf16` safety** on RTX 3080 Ti 12 GB (4K & 16K): inspect all tensor allocations, `decode.cache_clear()`, `del host`, autocast scopes, `reader_diagnostics` teacher-forced passes, `gdn_decay_telemetry` memory retention (`last_decay_tensor`), and optional `--calibrate-length-reader` strict separation from `copy_gen`.
   - **GDN decay interval math**: check exact index slicing for `init_to_query`, `directive_to_query`, `upd1_to_upd2`, `filler_pre_init`, `filler_post_dir` on both pairs and crossed quartets (no off-by-one, empty slice crash, or `log(0)` NaN!).
   - **16K reader diagnostics**: check EOS / punctuation / other-digit token ID resolution on BOTH `TinyTokenizer` AND real `Qwen2.5-1.5B-Instruct` tokenizer (if tokenizer is inspectable, check edge cases like missing tokens or multi-token punctuation!).
4. **Gate Aggregator Exactness (`kvbind_eval_gates.py`)**:
   - Independent `.jsonl.gz` uncompressed SHA-256 verification and row-by-row metric recomputation (check if `a2_gdn_clamp_one` / `a2_gdn_clamp_init` or `a4_additive` rows inside the same `.jsonl.gz` break panel counting or arm validation!).
   - Exact Turn-13 Stage C continuation thresholds (mean & min-seed floors + integrity checks), Stage D Gate D1, Gate D2, Gate D3 (+5 pp superiority & `-3 pp` noninferiority vs `a2_gdn`), Student-$t$ 95% CI (`2.776445` for `n=5`), document-level paired discordances, and cross-seed / vs-`s81` document disjointness.
5. **Run Existing + New Tests**:
   - Run `pytest -v remapkv/tests/test_kvbind.py` and verify tests actually exercise real failure paths (no tautological mocks).

## Output Format
1. **Verdict**: `PASS_P0_ZERO` or `FAIL_P0_FOUND`
2. **P0 Findings** (blocking bugs, math errors, leakage, GPU crashes, gate mismatches — exact `file:line` and concrete fix)
3. **P1 Findings** (important caveats or edge cases)
4. **P2 / Informational Notes**
5. **Verification Commands & Outputs**
