# Tier-1 Independent Forensic Audit — Turn-6 Official 5-Seed Gate-2 Confirmation & 3-Seed 4,500-Step 16K Convergence Sensitivity

Please respond strictly in **English**.

You are acting as an **independent, adversarial read-only forensic auditor (`gpt-6.3-astra @ ultra`, `read-only`)** for the **ReMapKV (MEIS v2.1.1)** repository at `/home/erzhu419/mine_code/MEIS` (branch `meis-v2-concentric-kv`).

## Audit Scope & Exact Artifacts to Verify

1. **Zero Code Drift Since Turn-6 Pre-Confirmation Freeze (`534f19cdfea78f80d54723f393537bdb5232516c` / `bb0ebbaf845ca4f688d2db5f164e40555b117e9b`)**:
   - Verify ZERO Python source code changes across `remapkv/` between Turn-6 frozen approval `534f19c` (`bb0ebbaf8`) and current `HEAD` (only archived ledgers, telemetry, and roadmap/diagnosis docs should differ).
   - Verify frozen `remapkv/phase2_benchmark.py` SHA-256 equals `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`.
   - Verify ZERO tracked diff in all frozen MEIS v1 directories (`phase1_mvp/`..`phase5_evaluation/`, `paper/`, `paper1/`, `paper3/`, `paper_unified/`, `reference/`).

2. **Full 120-Shard Official 5-Seed Gate-2 Confirmation Ledger Integrity (`remapkv/runs/phase2_gate2/turn6_confirm/`)**:
   - Inspect all 4 official 5-seed merged ledgers:
     1. `confirm_standard_revision_4096_5seed.json`
     2. `confirm_residual_contention_eta1_4096_5seed.json`
     3. `confirm_standard_revision_16384_5seed.json`
     4. `confirm_residual_contention_eta1_16384_5seed.json`
   - Reconcile ALL 120 merged runs against the 120 individual raw shard JSONs under:
     - `remapkv/runs/phase2_gate2/cluster/shards/confirm_4096_b4_s3000_e2048_stress256_dev1024_32c244979cf6/{standard_revision,residual_contention_eta1}/*/shard.json`
     - `remapkv/runs/phase2_gate2/cluster/shards/confirm_16384_b4_s3000_e2048_stress256_dev1024_32c244979cf6/{standard_revision,residual_contention_eta1}/*/shard.json`
   - Independently verify via Python scripts (NEVER trust pre-printed numbers):
     - Exact schema, protocol arguments (`confirm=True`, `steps=3000`, `batch_size=4`, `eval_pairs=2048`, `dev_pairs=1024`, `stress_pairs=256`, `lr=0.003`, `reader_lr_scale=0.15`, `lambda_e=2.0`, `aux_supervision=path_c`, `soft_fraction=0.0`, `use_read_norm=False`), `seeds=[21,22,23,24,25]`, `arms=[A0,A1,A2,A3,A4,A7]`.
     - Disjointness of all `data_seeds` (training vs primary vs dev vs stress across all 5 seeds AND between 4K and 16K confirmation panels!).
     - Identical per-seed `shared_reader_sha256`, `hardware`, and `torch_version` across 4K and 16K within each regime (`seeds 21–24` on RTX 3080 Ti; `seed 25` on RTX 2080 — explicitly verify no hardware mixing *within* any seed!).
     - Zero Triton fallbacks (`fallback_calls == 0`) across all 120 runs, and positive Triton launches on competitive serial arms.
     - All `360,000` training history entries (`120 × 3,000`) ordered and finite, and all `245,760` primary `paired_outcomes` digits independently decoded to reproduce exact `paired_both_correct`, `paired_pages_both_correct`, `conditional_copy_given_paired_pages`, and `common_hit_copy_accuracy`.
     - Independently call `remapkv.phase2_experiment.gate2()` (and `load_prior()`) from scratch on all 4 ledgers to verify the exact verdicts:
       - `confirm_residual_contention_eta1_16384_5seed.json` → `GATE2_CONFIRMED_PASS` (`quality_route=True` at BOTH 4K and 16K, `efficiency_route=False`, `contention_valid=True`, `min_serial_local_accuracy >= 0.90`).
       - `confirm_standard_revision_16384_5seed.json` → `GATE2_CONFIRMED_STOP`.
     - Independently recompute:
       - All 5-seed paired means, Student-$t$ 95% CIs (`df=4`), relative error reductions, and paired win count (`?/60`).
       - Homogeneous 4-seed RTX 3080 Ti subset (`seeds 21–24`) sensitivity vs full 5-seed (`seeds 21–25`) to verify whether `seed 25` (RTX 2080) inflated or deflated the 4K/16K pass.
       - Revision-world error decomposition (stale-page vs other-page errors) and control-world page errors across `10,240` pairs/arm.
       - Paired `local_kl_swap` differences and `local_flip_rate` on `swap_recurrent_state` and `swap_post_fork_kv`.
       - Paired length interaction $I_{\text{length}} = (A4 - b)_{16K} - (A4 - b)_{4K}$ (`df=4`).
       - Plateau pass rates (ordinary and strict 1 pp, both per-interval and overall).
       - `gpu_occupancy_telemetry.jsonl`: exact count of exclusive vs bulk-packed shards, confirming whether any efficiency/latency claim is tainted (only Quality Route is claimed; verify whether bulk GPU packing could affect Quality Route determinism/validity).

3. **Full 12-Shard 3-Seed 4,500-Step 16K Convergence Sensitivity Audit (`remapkv/runs/phase2_gate2/turn6_sens4500_16k/`)**:
   - Inspect `sens4500_residual_contention_eta1_16384_3seed.json` (and `..._seed12.json`) and reconcile against the 12 raw shards in `remapkv/runs/phase2_gate2/cluster/shards/pilot_16384_b4_s4500_e2048_stress64_dev1024_915ca674403e/residual_contention_eta1/*/shard.json`.
   - Verify exact protocol (`pilot=True`, `steps=4500`, `dev_checkpoints=[500,1000,1500,2000,2500,2750,3000,3500,4000,4250,4500]`, `seeds=[11,12,13]`, `arms=[A2,A3,A4,A7]`), exact `shared_reader_sha256` match against the Turn-5 3,000-step 16K pilot readers, `0/12` Triton fallbacks, `12/12` strict `T/T` plateau, `54,000` training steps, `24,576` decoded primary outcomes, and exact paired deltas / 95% CIs (`df=2`) / relative error reductions.

## Strict Severity Rubric & Output Structure

Classify findings strictly as:
- **P0 (Blocker / Scientific Invalidity)**: Code drift after freeze, benchmark tampering, data/eval leakage, shard-to-ledger mismatch, broken `gate2()` math, Triton fallback/backend corruption, fabricated metrics, or seed replacement.
- **P1 (Non-Blocking Methodological Caveat / Protocol Deviation to Disclose Prominently)**: E.g., cross-seed hardware heterogeneity (`seed 25` on RTX 2080 vs `seeds 21–24` on RTX 3080 Ti), partial bulk GPU packing affecting decode latency (making Efficiency Route invalid while leaving Quality Route intact), incomplete strict plateau on some baseline seeds at 3,000 steps.
- **P2 (Minor / Housekeeping)**: Formatting, file permissions, redundant seed-12 JSON alongside 3-seed JSON.

Produce a crisp, evidence-backed Markdown forensic report with:
1. **Executive Verdict (`PASS` / `PASS WITH DISCLOSED CAVEATS` / `FAIL`, exact `P0 / P1 / P2` counts)**
2. **Code Freeze & Frozen Asset Verification**
3. **120-Shard 5-Seed Confirmation Reconciliation & Independently Recomputed Tables**
4. **12-Shard 3-Seed 4,500-Step 16K Sensitivity Reconciliation**
5. **GPU Occupancy Telemetry, Hardware Heterogeneity & Plateau Audit**
6. **Itemized Findings (`P0`, `P1`, `P2`) & Anti-Overclaim Checklist for Turn-7 Web Review**
