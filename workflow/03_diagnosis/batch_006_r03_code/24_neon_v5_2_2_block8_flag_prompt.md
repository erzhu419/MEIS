# Surgical Patch v5.2.2 — Opt-In `--writer-block-size` (Supporting Turn-9 §7.2 `BLOCK=8` Rescue)

Please respond strictly in **English**. Modify ONLY `remapkv/regime2/rope_adapter.py`, `remapkv/regime2/stage0a_runner.py`, and `remapkv/tests/test_regime2_stage0.py`. Do NOT modify `remapkv/core.py`, `remapkv/phase2_benchmark.py`, or `remapkv/regime2/stage0a_benchmark.py`.

## Motivation
The Turn-9 §7.1 2×2 factorial (`E0..E3` + `C0_evicted`, `seed 78`, `BLOCK=32`) completed cleanly: `E0 = 75.0%`, `E1 = 65.6%`, `E2 = 0.0%`, `E3 = 0.0%`, `C0_evicted = 0.0%` (`mean_paired_train_loss = 0.6516 >= 0.129965`), returning `screen_gate = STOP`. Per Turn-9 §7.2 ("If E3 fails"), we are authorized to execute exactly one `BLOCK=8` smooth-gate evicted rescue experiment on a fresh seed (`seed 79`).

## Required Changes (Minimal & 100% Backwards-Compatible at Default `writer_block_size=32`)
1. **`remapkv/regime2/rope_adapter.py`**:
   - Add `block_size: int = BLOCK` (default `32`, must be positive integer) to `PrefixWriter.__init__`, `_Adapters.__init__`, `RopeAdapter.__init__`, and `adapter_resource_profile(..., block_size=BLOCK)`.
   - Replace hardcoded `BLOCK` inside `PrefixWriter._pool()` and `PrefixWriter.forward()` with `self.block_size`.
   - Include `self.block_size` in `_graphs` cache key if relevant (chunk size remains 16 blocks, so key already encodes shape, and including `self.block_size` is clean).
   - Update `adapter_resource_profile(config, arm, layers, block_size=BLOCK)` so `prefix_write_flops_per_token`, `total_request_adapter_flops`, and `recurrent_request_adapter_flops` accurately reflect `s // block_size` writer transitions (note: at `block_size=8`, 4K/16K writer transitions quadruple as documented in Turn-8 §5.A3, so `request_parity_by_arm` will naturally reflect the higher request budget relative to `BLOCK=32` `remapkv` when checked against `BLOCK=32` or stay self-consistent when `block_size=8` is explicitly configured!).
   - Keep `BLOCK = 32` default everywhere so ZERO existing callers or tests change behavior.
2. **`remapkv/regime2/stage0a_runner.py`**:
   - Add CLI flag `--writer-block-size` (int, default `BLOCK` = `32`, must be positive).
   - Thread `writer_block_size` into `RopeAdapter(..., block_size=args.writer_block_size)`, `_profiles` / `_verify_implementations`, `build_state_with_diagnostics(..., (end - 1) // block_size)`, `_writer_admissions` / `_block_regions` (`start // block_size`, `(end + block_size - 1) // block_size`), and record `writer_block_size=args.writer_block_size` in arm reports and verification records (keep `PRODUCTION_SETTINGS` unchanged at default `32` so pilot/merge gates never silently confuse `BLOCK=8` rescue shards with `BLOCK=32` pilot shards!).
3. **`remapkv/tests/test_regime2_stage0.py`**:
   - Add focused tests verifying `block_size=8` (Step-0 `0.0` diff, smooth-gate CUDA Graph parity against Cholesky, block-index alignment for `directive_block` and `_block_regions`, and accurate 4× writer transition FLOP accounting vs `block_size=32`).
   - Run `pytest -q remapkv/tests/test_regime2_stage0.py`, `git diff --check`, and verify `core.py`, `phase2_benchmark.py`, and `stage0a_benchmark.py` SHA-256 unchanged.
