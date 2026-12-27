# Tier-L Forensic Read-Only Audit — Portable Triton Scans, Eval Cache & Multi-GPU Sharding

**Response Language**: Respond strictly in English.
**Mode**: `read-only` forensic code & test audit (do NOT modify files).

## Scope
Inspect ALL uncommitted changes relative to `HEAD` (`66dc685`):
- `remapkv/triton_scans.py`
- `remapkv/phase2_models.py`
- `remapkv/phase2_experiment.py`
- `remapkv/scripts/cluster_env.sh`
- `remapkv/scripts/build_pilot_manifest.py`
- `remapkv/scripts/bench_triton_speedup.py`
- `remapkv/tests/test_triton_and_sharding.py`

## Concrete Forensic Checklist
1. **Frozen & Anti-Drift Guard**:
   - Confirm `git diff` has ZERO changes to frozen MEIS v1 directories and ZERO changes to `remapkv/phase2_benchmark.py` (SHA-256 `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`).
   - Confirm ZERO changes to existing tests (`test_gate0_math.py`, `test_benchmark_phase1.py`, `test_phase2.py`).
2. **Mathematical & Gradient Equivalence (`remapkv/triton_scans.py` + `phase2_models.py`)**:
   - Audit EVERY forward and backward equation for `editable_chunk_scan` (`A3/A4`), `gdn_chunk_scan` (`A2/A1`), and `slots_chunk_scan` (`A7`):
     - Does `editable` preserve bitwise no-op on `(M, G)` when `all(alpha_c == 0)`?
     - Are Cholesky / triangular solves / `G_inv` refreshed whenever `G` changes, with zero stale-factor bugs (including nonzero initial `G0`)?
     - Is the support clamping derivative, `guarded_directional_innovation` eps=`1e-6` guard, `deadzone_gate` closed-gate subgradient at `p == tau`, Frobenius projection backward (`max_frob_norm=16.0`), and WY lower/upper triangular transpose backward 100% exact?
     - Do ALL `tl.dot` calls enforce `allow_tf32=False` (IEEE FP32)?
     - Are there any host-device syncs inside Triton wrappers that break CUDA Graph capture?
     - Does `swap=True` and `decode_step` (`length==1`, `cache != None`) remain mathematically exact and fair across all arms (no unfair `profile_decode` latency bias)?
3. **Eval Cache, Checkpoint/Resume, Reader Cache & Shard Merging (`phase2_experiment.py` + `build_pilot_manifest.py`)**:
   - Verify the eval batch cache NEVER mutates cached tensors, NEVER leaks across regimes/seeds/options, and NEVER alters RNG state for training batches.
   - Verify `--resume-from` restores exact `model`, `optimizer`, `scheduler`, `step`, `history`, `initial_metrics`, and RNG state, and verify `--reader-cache-dir` validates `shared_reader_sha256` + is safe against concurrent writers on the same node!
   - Verify `--merge-shards` checks config/protocol/hardware consistency, rejects duplicate `(seed, arm)` or incomplete shards, and recomputes `gate2(...)` faithfully (including `--prior-4k` compatibility when seeds are distributed across different GPU hardware models!).
   - Verify `build_pilot_manifest.py` emits valid `scheduler.py submit-jsonl` fields (`cwd`, `cmd`, `ckpt_dir`, `ckpt_glob`, `resume_flag`, `result_dir`, `local_result_dir`, `stage_excludes`, `vram`, `progress_total`).

## Verdict Format
Report concrete findings classified strictly as **P0** (correctness/math/leakage/crash blocker), **P1** (real reliability/portability edge case), or **P2** (minor polish), citing exact file paths and line numbers. End with `VERDICT: PASS` (if P0=0) or `VERDICT: FAIL` (if P0>0).
