You are the independent Tier-1 forensic code and ledger auditor (`read-only`, `gpt-6.3-astra @ ultra`) for the ReMapKV (`MEIS v2.1.1`) project on branch `meis-v2-concentric-kv`.

Please respond strictly in **English**.

## Audit Scope
Verify the integrity, mathematical equivalence, anti-cheating compliance, and exact ledger accuracy of all changes since commit `0bf6a1f` (`0bf6a1f..HEAD`) and all 10 merged Turn-5 pilot/ablation ledgers (90 completed runs across 4K and 16K).

### 1. Code Diff Audit (`git diff 0bf6a1f..HEAD` on `remapkv/*.py`, `remapkv/scripts/*.py`, `remapkv/tests/*.py`)
Inspect ONLY the active code changes since `0bf6a1f`:
- `remapkv/phase2_experiment.py`: skipping `_BatchGraph` capture when `chunk == 1` in `evaluate()` and `offset_and_lag_sweep()` (commit `2837533`). Verify zero change to accuracy/metrics/eval protocol.
- `remapkv/triton_scans.py` & `remapkv/phase2_models.py`: eval-only `C=1` (`allow_unit`) Triton fusion for `editable` (commit `9530a51`). Verify:
  1. Mathematically bit-faithful / FP32-exact (`allow_tf32=False`) in `_editable_fwd` when `C=1, P=16, TRAIN=False, HISTORY=False`.
  2. Strict guards prevent `C=1` Triton dispatch during single-token `decode_step` (`L < 16`), during `training` (`requires_grad` / `grad_enabled`), during `swap` (`return_M_history=True`), and for `gdn`/`slots`.
  3. Zero interference with `profile_decode` fairness (`decode_step` stays on eager reference).
- `remapkv/scripts/build_pilot_manifest.py` & `remapkv/tests/test_triton_and_sharding.py`: `--placement {auto,per-seed,pool}` emitting `allowed_nodes` vs `require_node`. Verify unique destinations, hardware-pairing safety for `--confirm`, and test coverage.
- Frozen assets check: verify ZERO diff in frozen MEIS v1 directories (`phase1_mvp/`..`phase5_evaluation/`, `paper*/`, `boxing-gym/`, `reference/`), and verify SHA-256 of `remapkv/phase2_benchmark.py` equals `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`.

### 2. Full Forensic Verification of All 10 Merged Turn-5 Ledgers (90 Shards)
Inspect with Python scripts (read-only) all 10 files:
- `remapkv/runs/phase2_gate2/turn5_pilot_4k/pilot_standard_revision_4096_3seed.json` (18 runs)
- `remapkv/runs/phase2_gate2/turn5_pilot_4k/pilot_residual_contention_eta1_4096_3seed.json` (18 runs)
- `remapkv/runs/phase2_gate2/turn5_ablation_4k/B1_c1_eta0_lr1.0_4096_3seed.json` (6 runs)
- `remapkv/runs/phase2_gate2/turn5_ablation_4k/B2_c1_eta0_lr0.15_4096_3seed.json` (6 runs)
- `remapkv/runs/phase2_gate2/turn5_ablation_4k/B3_c1b_eta0_lr1.0_4096_3seed.json` (6 runs)
- `remapkv/runs/phase2_gate2/turn5_ablation_4k/B4_c1b_eta0_lr0.15_4096_3seed.json` (6 runs)
- `remapkv/runs/phase2_gate2/turn5_ablation_4k/ISO_c1b_eta1_A3_isolate_local_qkv_4096_3seed.json` (3 runs)
- `remapkv/runs/phase2_gate2/turn5_ablation_4k/CVA_c1b_eta1_A3_centered_va_loss_4096_3seed.json` (3 runs)
- `remapkv/runs/phase2_gate2/turn5_pilot_16k/pilot_standard_revision_16384_3seed.json` (12 runs)
- `remapkv/runs/phase2_gate2/turn5_pilot_16k/pilot_residual_contention_eta1_16384_3seed.json` (12 runs)

Verify programmatically for EVERY ledger:
1. `complete == True` and exact expected run count (`18+18+6+6+6+6+3+3+12+12 = 90`).
2. `scan_backend.fallback_count_delta == 0` across all 90 runs and positive fused Triton launch counts for every serial arm (`A2/A3/A4/A7`).
3. Within each seed of each ledger: matching `shared_reader_sha256`, matching `hardware` & `torch_version`, matching `data_seeds` (primary/dev/stress), matching hyperparameters (`steps=3000`, `batch_size=4`, `eval_pairs=2048`, `lr=0.003`, `reader_lr_scale=0.15`, `lambda_e=2.0`, `aux_supervision=path_c`, `soft_fraction=0.0`, `use_read_norm=False`), and distinct `initial_state_sha256` per arm/seed where expected (and check whether `A3`/`A4` share matching pretrained reader weights).
4. Recompute paired 3-seed Student-t 95% CIs (`A4` minus `A2/A3/A7` for pilots, `A4` minus `A3` for `B1..B4`) directly from `paired_outcomes` / `paired_both_correct`, verify `contention_valid` and `min_serial_local_accuracy` on `eta=1` regimes, and verify exact `D_collateral`, `nuisance_total`, `local_kl_swap`, `plateau` (`passed` and `strict_1pp_passed`), and stress-suite means.
5. Check for any hidden protocol flaws, leakage, reward hacking, co-tenancy latency contamination, or missing caveats that MUST be disclosed transparently in our Turn-6 Web Review dossier (`05_plan_fidelity_and_integrity_audit.md`).

### Required Output Format
Produce a concise, forensic Markdown report with:
1. **Verdict**: `PASS` or `FAIL` (explicit `P0` count and `P1` count).
2. **Code Diff & Frozen Asset Verification** (exact SHAs, guard verification).
3. **90-Run Ledger Integrity Verification** (table of all 10 ledgers: run count, `complete`, `fb=0`, `shared_reader_sha256` match, `hardware` match, independently recomputed headline means & paired 95% CIs).
4. **Findings List (`P0` / `P1` / `P2`)**: strictly grounded in concrete code lines or ledger facts (no off-roadmap speculation). Explicitly note any caveats (e.g. 16K pilot GPU co-tenancy latency variance, `seed 12 A2/A3` 16K `[2500->2750]` `+2.15 pp` plateau flag, 4K `A4-A3 = +4.35 pp` vs `+5 pp` threshold).
