# Neon Surgical Harness — Batch 002 Auto Performance Optimization Detour (4K CUDA CUDAGraph & Sweep Deduplication)

You are executing an **equivalence-preserving performance optimization detour** (`research-relay-workflow` §2D) under Neon's Surgical Harness after `cProfile` (`perf_cprofile_top.txt`) and a 4K CUDA timing probe revealed that eager `A4` training took **`2,439 ms/step`** (`40.6 min` per 1,000-step seed, exceeding the 20-minute local-op threshold) and `offset_and_lag_sweep` repeated `C=1` 32× redundantly.

**Language Requirement**: All code comments, docstrings, and your final report MUST be written strictly in **English**.

## 1. Profiled Root Causes (Already Verified on Local RTX 4060 8 GiB)
1. `remapkv/phase2_models.py:254`: `checkpoint(self._scan, ...)` activates at `length >= 2048`, doubling the 256-chunk Python loop dispatch (`60,660` `pack_hook` calls, `5.08s` backward / `2.83s` forward per 3 steps) even though 4K peak VRAM without checkpointing is only `261–962 MiB` (`batch_size=1`) or `932–3,626 MiB` (`batch_size=4`).
2. `remapkv/phase2_models.py:139`: `torch.eye(self.dim, ...)` is reallocated 256× per forward pass inside `_editable_chunk`.
3. `remapkv/phase2_experiment.py:train()`: eager Python dispatch across 256 chunks makes `A2=1015ms`, `A4=2439ms`, `A7=723ms` per step, whereas `torch.cuda.CUDAGraph` without checkpointing at 4K was benchmarked at `A2=74.4ms` (**13.6× faster**), `A4=178.0ms` (**13.7× faster**), `A7=86.0ms` (**8.4× faster**).
4. `remapkv/phase2_experiment.py:offset_and_lag_sweep()`: iterates `for offset in range(32)` even for `chunk=1` (32× redundant repeats of `offset % 1 == 0` on the slowest 4,096-step sequential path!), `chunk=4` (8× redundant), and `chunk=16` (2× redundant), with `stress_pairs=64` per cell (`65,536` 4K pairs per seed).

## 2. File Whitelist (STRICT — Do NOT Edit Outside This List)
- `remapkv/phase2_models.py`
- `remapkv/phase2_experiment.py`
- `remapkv/tests/test_phase2.py`
- Regenerated smoke ledgers ONLY: `remapkv/runs/phase2_gate2/smoke_standard_revision_route_only_4096.json` and `remapkv/runs/phase2_gate2/smoke_residual_contention_route_only_4096.json`

**Hard Anti-Drift Ban**:
- DO NOT modify `remapkv/phase2_benchmark.py`, Batch 001 files (`remapkv/core.py`, `remapkv/benchmark.py`, `remapkv/phase1_experiment.py`, `remapkv/tests/test_gate0_math.py`, `remapkv/tests/test_benchmark_phase1.py`), or any frozen MEIS v1 file.
- DO NOT change any model math, parameter counts, `state_dict()` persistent keys (preserve exact `A3`/`A4` state-dict match!), `resource_profile()`, loss definitions, or evaluation metrics.
- DO NOT launch the full multi-seed `--pilot` or `--confirm` run (only run pytest, smokes, and a brief timed canary).

## 3. Exact Required Changes

1. **`remapkv/phase2_models.py`**:
   - In `RecurrentMixer.__init__`: register `self.register_buffer("_eye", torch.eye(self.dim), persistent=False)` and use `self._eye` (cast only if dtype/device differs) inside `_editable_chunk` instead of allocating `torch.eye` every chunk.
   - In `RecurrentMixer.forward`: gate gradient checkpointing on `torch.is_grad_enabled() and (length > 4096 or b > 8) and not swap` (and likewise in `NoPESparseRemotePlusLocalAttention.forward`, gate checkpointing on `q.size(1) > 4096 and torch.is_grad_enabled()`), keeping 16K memory-safe while disabling unnecessary 4K checkpointing.

2. **`remapkv/phase2_experiment.py`**:
   - In `train()`:
     - Use `AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=args.device.startswith("cuda"))`.
     - Add an equivalence-preserving CUDA Graph fast path when `args.device.startswith("cuda") and args.seq_len <= 4096 and args.batch_size <= 4 and args.steps >= 10` (cleanly toggleable via `--no-cuda-graph` flag for testing/debugging, default enabled on CUDA):
       - Bucket captured graphs by query count `Q = batch.query_positions.numel()` (and `regime`/`aux_supervision`, which are fixed per `train()` call).
       - Run standard eager forward+backward on `_gradient_cosines` steps (`args.pilot and step in (0, args.steps // 2, args.steps - 1)`), and warm up each `Q` bucket for 2 eager steps on a side stream before capturing `torch.cuda.CUDAGraph`.
       - Inside the captured graph: zero grads (`optimizer.zero_grad(set_to_none=True)` before capture or inside? Carefully verify PyTorch CUDAGraph rules — call `optimizer.zero_grad(set_to_none=False)` or zero grad buffers inside the graph, run `model(static_tokens, positions=static_pos)`, compute `loss_terms`, sum `total`, call `total.backward()`). Copy each step's fresh tensors into the static buffers (`tokens`, `query_positions`, `gold_pages`, `gold_payloads`, and `local_values`/`event_labels` when active), replay the graph, then run `clip_grad_norm_(..., error_if_nonfinite=True)`, `optimizer.step()`, and `schedule.step()` outside the graph!
       - Be extra careful with `A0` (`local_logits=None` / `event_logits=None`) and both regimes (`standard_revision` & `residual_contention`) and both supervision modes (`route_only` & `route_plus_event`)!
       - Clean up captured graphs at the end of `train()` (`del graphs; torch.cuda.empty_cache()`) so VRAM never leaks across arms/seeds!
   - In `evaluate()`:
     - Add an optional CUDA Graph fast path for repeated fixed-shape `no_grad` inference batches (when `not swaps and not oracle and args.device.startswith("cuda") and args.seq_len <= 4096 and pairs >= args.eval_batch_size` and not `--no-cuda-graph`, carefully preserving the `observed` key-geometry hook on `PRIMARY`/`object_only` or capturing the hooked projection tensor into a static buffer as well!). Ensure clean teardown (`del graph`) so VRAM never accumulates across stress slices or chunk replays.
   - In `offset_and_lag_sweep()`:
     - Match the locked plan (`md/MEIS_v2_1_remapkv_plan.md` §4.2 item 5: *"every update offset mod C; post-update lags 1, 2, 4, 8, 16, 32, 128, 512; compare C in {1, 4, 16, 32}"*): iterate `grid = [(offset, lag) for offset in range(chunk) for lag in LAGS]` (for `args.smoke`, keep `[(0, 1), (min(15, chunk - 1), 32)]`).
     - Add CLI argument `--sweep-pairs` (int, default `2` for smoke, `min(args.stress_pairs, 8)` for pilot/confirm) and use `args.sweep_pairs` inside `offset_and_lag_sweep()` (while keeping `args.stress_pairs` unchanged for all other stress slices!). Check `load_prior()` remains compatible with existing tests.

3. **`remapkv/tests/test_phase2.py`**:
   - Add a CUDA equivalence test verifying that for `A0`, `A2`, `A4`, `A7` (both `standard_revision` and `residual_contention`, both `route_only` and `route_plus_event`), `train()` with CUDA Graphs matches `train()` with `--no-cuda-graph` over 12 steps (including both `Q=2` and `Q=4` slices!) to tight numerical tolerance (`max abs param diff < 1e-4`, `max loss diff < 1e-4`), and that `evaluate()` with CUDA Graphs matches eager `evaluate()` (`< 1e-5`)!

## 4. Required Verification Commands & Report
1. Run `/usr/bin/python3 -m pytest remapkv/tests/ -q` — ALL tests (including new CUDA Graph equivalence tests) MUST pass with `0` failed, `0` skipped.
2. Run a timed 4K CUDA benchmark comparing BEFORE (from probe: `A2=1015ms`, `A4=2439ms`, `A7=723ms`) vs AFTER for `A0, A1, A2, A3, A4, A7` on:
   - 50-step `train()` (`batch_size=1` AND `batch_size=4`),
   - 512-pair `evaluate()` (`PRIMARY`),
   - Full `offset_and_lag_sweep()` (`--sweep-pairs 8`) for `A2` and `A4`,
   and report exact projected wall-clock for a 6-arm 3-seed 4K pilot!
3. Regenerate BOTH 4K CUDA smoke ledgers:
   - `/usr/bin/python3 -m remapkv.phase2_experiment --smoke --regime standard_revision --device cuda`
   - `/usr/bin/python3 -m remapkv.phase2_experiment --smoke --regime residual_contention --device cuda`
4. Verify zero changes outside the whitelist (`git status --short`, SHA-256 of `phase2_benchmark.py` unchanged, Batch 001 & frozen v1 unchanged).
