# Neon Surgical Harness Prompt — Phase II Portable Triton Scan Acceleration, Eval Caching & Multi-GPU Cluster Sharding

**Response Language**: Respond strictly in English.

## 1. Objective & Verified Bottleneck Evidence
Stage 4B (`66dc685`) finished cleanly on local RTX 4060 (15 × 2,000-step 4K runs took `1h35m`; `A4` won all three conditions by `+16.2 pp`, `+18.4 pp`, and `+3.9 pp`). However, single-GPU runtime is now the primary bottleneck for our upcoming 3-seed 4K pilot and 5-seed 4K+16K confirmation runs:
- `A0` (no `RecurrentMixer`) runs 4K `B=4` CUDAGraph+AdamW in **`30.7 ms/step` (`61s` for 2,000 steps)** and 16K `B=1` eager in **`52.6 ms/step`**.
- `A3/A4` take **`~250 ms/step` (`566s` per 2,000-step arm on RTX 4060; `195 ms/step` on RTX 3080 Ti)**, `A7` takes **`~220 ms/step` (`504s`)**, and `A2` takes **`~140 ms/step` (`305s`)**.
- CPU `generate_batch(B=4, L=4096)` takes only `~5–7 ms/step`.
- **Root cause**: `RecurrentMixer._scan` iterates in Python over `256` chunks (4K) or `1,024` chunks (16K), launching ~10,000 tiny `32×32` / `16×32` CUDA kernels (`cholesky_ex`, `2× solve_triangular`, WY `solve_triangular`, `signed_norm`, `torch.eye`, and their autograd backwards) per step. Even worse, in `A3/A4` after warmup, `>95%` of chunks have `alpha_c == 0` (no writes at all), yet `_editable_chunk` still recomputes `cholesky_ex((G + G.mT) * 0.5 + I)` and `mode_w_chunk_wy` on every single chunk!

Your job is to deliver **strictly equivalence-preserving, cross-cluster portable GPU acceleration + eval caching + resumable multi-GPU sharding** across all three recurrent families (`A2`, `A3/A4`, `A7`) with **ZERO scientific or mathematical drift**.

## 2. Hard Portability, Fairness & Freeze Constraints (DO NOT VIOLATE)
1. **Frozen Files (ZERO DIFF)**:
   - NEVER modify any frozen MEIS v1 files (`phase1_mvp/`..`phase5_evaluation/`, `paper*/`, `boxing-gym/`, `reference/`).
   - NEVER modify `remapkv/phase2_benchmark.py` (its SHA-256 `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98` MUST remain identical).
   - Do NOT weaken or skip any existing test in `remapkv/tests/test_gate0_math.py`, `test_benchmark_phase1.py`, or `test_phase2.py`.
2. **Cross-Cluster Portability (PyTorch 2.4 + Triton 3.0 through PyTorch 2.8 + Triton 3.4)**:
   - Our cluster runs:
     - `jtl110gpu2` / `jtl110gpu` (RTX 3080 Ti SM86): Python 3.11, **PyTorch 2.4.0/2.4.1+cu121**, **Triton 3.0.0** (`torch.cuda._compile_kernel` does NOT exist!).
     - `jtl311linux` (RTX 2080 SM75): Python 3.11, **PyTorch 2.4.1+cu121**, **Triton 3.1.0**.
     - `local` (RTX 4060 SM89): Python 3.10, **PyTorch 2.8.0+cu128**, **Triton 3.4.0**.
   - **NEVER use `torch.cuda._compile_kernel` in Phase II** or Triton 3.4-only APIs. Use only stable core Triton 3.0+ ops (`tl.load`, `tl.store`, `tl.dot(..., allow_tf32=False)`, `tl.sum`, `tl.where`, `tl.arange`, `tl.exp`, `tl.log`, `tl.sqrt`, `tl.sigmoid`, `tl.maximum`, `tl.minimum`, `tl.abs`).
   - **CRITICAL PRECISION GUARD**: ALWAYS pass `allow_tf32=False` (or `input_precision="ieee"` — prefer `allow_tf32=False` if supported on both Triton 3.0 and 3.4, verify on local Triton 3.4!) on every `tl.dot` so FP32 IEEE precision is preserved on Ampere/Ada GPUs!
   - Support `REMAPKV_DISABLE_TRITON=1` environment toggle (plus clean automatic fallback to the exact PyTorch reference whenever: CPU tensor, Triton import/compile unavailable, non-FP32, non-standard `D` or `C` not supported by kernel, `pending` non-empty, or `chunk_size == 1` Mode S).
   - **ZERO host-device syncs (`.item()`, `.any()`, `.nonzero()`) inside forward/backward wrappers** so `_BatchGraph` CUDA Graph capture & replay works seamlessly WITH Triton enabled!
3. **Cross-Arm Fairness Guard**:
   - Accelerate **`A2` (`gdn_chunk_wy`)**, **`A3/A4` (`_editable_chunk`)**, AND **`A7` (`_slots_chunk`)** symmetrically during full-sequence scan (`RecurrentMixer.forward`).
   - Do **NOT** alter single-token `decode_step` semantics or bias `profile_decode` latency between arms (`decode_step` passes `length == 1` with `cache != None`, which naturally uses the single-token path; verify `profile_decode` remains fair and unchanged in behavior).

## 3. File Whitelist (Allowed Creates / Edits)
- **Create** `remapkv/triton_scans.py`
- **Edit** `remapkv/phase2_models.py` (hook fused Triton scans into `RecurrentMixer.forward` / `_scan`, hoist `signed_norm(k)`/`signed_norm(v)` outside chunk loop, pre-cache `_eye` / `_chunk_eye`, keep exact fallback path intact)
- **Edit** `remapkv/phase2_experiment.py` (add bounded CPU eval-batch cache, shard/checkpoint/resume CLI flags, `--merge-shards`, `--reader-cache-dir`, and `SCHEDULEURM_PROGRESS` progress emission — 100% backward-compatible with all existing CLI flags and tests)
- **Edit** `remapkv/stage4b_canary.py` (optional: reuse cached eval batches cleanly without altering any seeds, hashes, or output schema)
- **Create** `remapkv/scripts/cluster_env.sh`
- **Create** `remapkv/scripts/build_pilot_manifest.py`
- **Create** `remapkv/scripts/bench_triton_speedup.py`
- **Create** `remapkv/tests/test_triton_and_sharding.py`

## 4. Detailed Technical Specifications

### Part A — Portable Fused Triton Forward + Backward Chunk Scans (`remapkv/triton_scans.py`)
Design clean, well-documented `torch.autograd.Function` wrappers for all three memory families (`B*H` parallel thread blocks along grid axis 0, keeping the `D×D` state resident in SRAM/registers across ALL chunks `0 .. N_chunks - 1` so there is **1 forward kernel launch + 1 backward kernel launch** for the entire `L=4096` or `L=16384` sequence!):

1. **Editable Scan (`A3` & `A4`: `editable_chunk_scan`)**:
   - Inputs: `M0 (BH, D, D)`, `G0 (BH, D, D)`, `Q (BH, L, D)`, `K (BH, L, D)` (already `signed_norm`-normalized), `V (BH, L, D)` (already `signed_norm`-normalized), `valid (BH, L)` (`good_k & good_v`, uint8/bool), `X (BH, L, D)` (already `admission_ctx`-projected for `full_admission=True`), `W_stats (D, 3)`, `W_out (1, D)`, `b_out (1,)`, plus constants `tau=0.4`, `max_frob_norm=16.0`, `C=16`, `D=32` (support power-of-2 `D in (16, 32, 64)` and `C in (4, 8, 16, 32)` via `tl.constexpr`, falling back cleanly otherwise).
   - **Hoisted preprocessing**: `k, good_k = signed_norm(k)` and `v, good_v = signed_norm(v)` computed ONCE outside the scan over `(B, H, L, D)`.
   - **Forward kernel (`grid=(BH,)`)**:
     - Keep `M [D, D]`, `G [D, D]`, and `G_inv [D, D]` (or `L [D, D]`) in SRAM/registers across chunks `c = 0 .. N-1`.
     - Initialize `G_inv = I` when `G0 == 0` (or compute `(sym(G0)+I)^{-1}` in PyTorch before launch if `G0` is nonzero).
     - Track a scalar dirty flag `dirty`! Whenever `dirty != 0`, recompute exact Cholesky `L = cholesky(0.5*(G + G^T) + I)` and `G_inv = L^{-T} L^{-1}` (or direct triangular solve with `L`) directly from `G` — **NEVER suffer cumulative Sherman-Morrison drift on dense step-0 writes**, while **SKIPPING Cholesky completely on the ~95% of chunks where the previous chunk had `all(alpha_c == 0)`**!
     - Per chunk `c`:
       1. `read_c = Q_c @ M^T`, `pred_c = K_c @ M^T`.
       2. `Y_c = K_c @ G_inv` (exact `(sym(G)+I)^{-1} K_c^T`, transposed!), `norm_sq = sum(K_c^2, -1)`, `raw_sup = norm_sq - sum(K_c * Y_c, -1)`, `support = clamp(raw_sup, 0, norm_sq)`.
       3. `pred_norm = sqrt(sum(pred_c^2, -1))` (careful with 0-norm gradient: match `prediction.norm(dim=-1)` / `guarded_directional_innovation` exact eps=`1e-6` behavior!).
       4. `innovation = guarded_directional_innovation(pred_c, V_c, eps=1e-6)`: when `min(pred_norm, v_norm) < 1e-6`, `innovation = 0` and gradients w.r.t. `pred_c, V_c` from innovation are `0`!
       5. Admission MLP (`full_admission=True`): `h_pre = X_c + stats @ W_stats^T`, `h = silu(h_pre)`, `logits_c = h @ W_out^T + b_out`.
       6. `alpha_c = deadzone_gate(logits_c, tau=0.4, valid=valid_c)`: `relu((sigmoid(logits_c) - tau) / (1 - tau)).clamp_max(1) * valid_c` (strictly `0` gradient when closed `p <= tau` or invalid or saturated!).
       7. Save per-chunk state needed for backward: `M_pre[c]`, `G_inv[c]` (or `Y_c[c]`), `alpha_c`, `raw_sup`, `h_pre`, etc. (Note: at 4K `BH=32, N=256`, saving `M_pre` + `G_inv` is only `64 MB`; at 16K `BH=8, N=1024`, only `64 MB`! Even better, check if saving `M_pre` and `Y_c` (`16×32` = `2 KB` instead of `4 KB`!) uses even less VRAM — YES! Look at the backward pass: `d_support/dG = (d_sup * Y_c)^T @ Y_c` and `d_support/dK = 2 * d_sup * (K_c - Y_c)` ONLY NEED `Y_c [C, D]`, NOT `G_inv [D, D]`!!Wait — `dG` flows backward through `G_new = G_old + (K_c * alpha_c)^T @ K_c`, which is linear in `G_old`, so `dG_prev = dG_next + (d_sup * Y_c)^T @ Y_c`! **YOU DON'T EVEN NEED TO SAVE `G_inv` PER CHUNK FOR BACKWARD — SAVING `Y_c [C, D]` IS HALF THE MEMORY (`16 MB` AT 4K!) AND EXACT!!**).
       8. **Sparse Write Short-Circuit**: Check `any_active = tl.max(alpha_c, axis=0) > 0.0`. ONLY if `any_active`:
          - Compute `U = triu(K_c @ K_c^T, diagonal=1)` (`C×C`), `rhs = (V_c - pred_c) * alpha_c[:, None]`.
          - Solve unit lower-triangular `(I + alpha_c[:, None] * U^T) E = rhs` in SRAM (`C=16` iterations).
          - `M_unproj = M + E^T @ K_c`, `G = G + (K_c * alpha_c[:, None])^T @ K_c`.
          - Apply Frobenius ball projection `max_frob_norm = 16.0` to `M_unproj` -> `M`, save `scale_frob` (or `M_unproj` norm) for exact backward!
          - Set `dirty = 1`.
          Else (`all(alpha_c == 0)`): leave `M, G` bitwise untouched and `dirty = 0`!
     - Also support optional `return_M_history=True` (no_grad / inference mode!) so `swap=True` interchange evaluation on `A3/A4` can compute `q @ _donor(M_pre).mT` and `_state_diff(M_pre)` in 2 vectorized PyTorch ops without falling back to the slow Python loop!
   - **Backward kernel (`grid=(BH,)`)**:
     - Exact reverse-mode sweep `c = N-1 .. 0`, carrying `dM [D, D]` and `dG [D, D]` in SRAM/registers!
     - Exact adjoint of Frobenius projection (when `||M_unproj||_F > 16.0`: `dM_unproj = s * (dM - <dM, M_proj> / 16^2 * M_proj)` where `s = 16 / ||M_unproj||_F`).
     - Exact adjoint of WY chunk update when `any_active`:
       - From `M_unproj = M + E^T @ K_c`: `dE = K_c @ dM_unproj^T` (`[C, D]`), `dK_c += E @ dM_unproj` (`[C, D]`).
       - From `(I + diag(alpha) U^T) E = rhs`: solve transpose unit **upper**-triangular `(I + U diag(alpha)) d_rhs = dE` (`C=16` backward steps!).
       - From `lower = I + diag(alpha) U^T`, `d_lower = -(d_rhs @ E^T)` masked to strict lower triangle `i > j`:
         - `d_alpha_from_lower[i] = sum_{j < i} d_lower[i, j] * U^T[i, j]`.
         - `d_Ut[i, j] = d_lower[i, j] * alpha[i]` (`i > j`), and since `U^T[i, j] = <k_i, k_j>` (`i > j`), `dK_c += (d_Ut + d_Ut^T) @ K_c`!
       - From `rhs = alpha[:, None] * (V_c - pred_c)`:
         - `d_alpha_from_rhs = sum(d_rhs * (V_c - pred_c), -1)`
         - `dV_c += d_rhs * alpha[:, None]`
         - `d_pred_from_wy = -d_rhs * alpha[:, None]`
       - From `G_new = G + (K_c * alpha)^T @ K_c`:
         - `d_alpha_from_G = sum((K_c @ dG_sym) * K_c, -1)` (with `dG_sym = 0.5*(dG + dG^T)` or `dG + dG^T`: carefully verify `d(K^T diag(a) K) = sum_i a_i k_i k_i^T` -> `d/da_i = k_i^T dG k_i`, `d/dk_i = a_i (dG + dG^T) k_i`!).
         - `dK_c += alpha[:, None] * (K_c @ (dG + dG^T))`
     - Exact adjoint of `deadzone_gate`, `admission_out`, `silu`, `admission_stats`, `support` (`dG += (d_sup * Y_c)^T @ Y_c`, `dK_c += 2 * d_sup[:, None] * (K_c - Y_c)` gated by `(raw_sup > 0) & (raw_sup < norm_sq)`), `pred_norm`, `guarded_directional_innovation`, `pred_c = K_c @ M^T`, and `read_c = Q_c @ M^T`!
     - Accumulate `dW_stats_bh [BH, D, 3]`, `dW_out_bh [BH, 1, D]`, `db_out_bh [BH, 1]` per thread block (ZERO atomicAdd!) and sum over `BH` in PyTorch!
     - **Note on `length > 4096` checkpointing**: When the Triton scan is used, DO NOT wrap it in PyTorch `checkpoint(self._scan, ...)` (which would double 16K runtime by running the forward kernel twice!) because the fused Triton scan already keeps VRAM `< 200 MB` at 16K! Keep the `checkpoint` guard only for the PyTorch fallback path.

2. **GDN Scan (`A2` / `A1`: `gdn_chunk_scan`)**:
   - Fuse the entire `N_chunks` scan of `gdn_chunk_wy` into 1 forward Triton kernel + 1 backward Triton kernel (`grid=(BH,)`, keeping `S [D, D]` in SRAM/registers across all chunks, solving the `C×C` unit-lower-triangular WY system in SRAM, saving `S_pre [BH, N, D, D]` and `E [BH, N, C, D]` for exact reverse-mode backward!).
   - Match `gdn_chunk_wy` exact semantics (`S_i = a_i S_{i-1} + e_i k_i^T`, `e_i = beta_i (v_i - a_i S_{i-1} k_i)`, causal post-write read `read_i = q_i @ S_i^T`).
   - Also support optional `return_chunk_states` or fast fallback for `swap=True`.

3. **Slot Resolver Scan (`A7`: `slots_chunk_scan`)**:
   - Fuse the entire `N_chunks` scan of `_slots_chunk` into 1 forward Triton kernel + 1 backward Triton kernel (`grid=(BH,)`, keeping `S_k [D, D]` and `S_v [D, D]` in SRAM/registers across all chunks!).
   - Inside each chunk `c`, iterate `i = 0 .. C-1` in SRAM:
     - `w_i = sigmoid(logit_i) * softmax(slot_logits_i)` (can precompute `w` vectorized in PyTorch BEFORE kernel! Even cleaner and lets PyTorch handle `sigmoid`/`softmax` backward effortlessly!).
     - **YES!** Precompute `w = logits.sigmoid().unsqueeze(-1) * slot_logits.softmax(-1)` (`[BH, L, D]`) in PyTorch BEFORE the Triton kernel! Then the Triton kernel takes `(S0_k, S0_v, Q, K, V, w)` and runs:
       - `S_k = (1 - w_t[:, None]) * S_k + w_t[:, None] * k_t[None, :]`
       - `S_v = (1 - w_t[:, None]) * S_v + w_t[:, None] * v_t[None, :]`
       - `attn = softmax(sqrt(D) * (q_t @ S_k^T))`
       - `read_t = attn @ S_v`
     - Save per-chunk boundary `(S_k_pre[c], S_v_pre[c])` (`[BH, N_chunks, D, D]` each — tiny!) and inside the backward kernel recompute the `C=16` local token states from `S_pre[c]` in SRAM, then run reverse `i = C-1 .. 0` accumulating `dS_k, dS_v` in registers to produce exact `(dS0_k, dS0_v, dQ, dK, dV, dw)`! That eliminates ALL `16×16×32` log-retention tensors AND all 256 chunk launches!

### Part B — Eval Batch Caching, Resumable Sharding & Cluster Launchers
1. **Bounded Eval Batch Cache (`remapkv/phase2_experiment.py` & `stage4b_canary.py`)**:
   - Add a lightweight bounded CPU LRU cache (default max 32 entries, toggleable via `REMAPKV_EVAL_CACHE=0`) for deterministic `generate_batch(...)` calls inside `evaluate(...)` (returning non-blocking `.to(device)` views or cloning static CPU tensors cleanly without mutating cached tensors). Must NOT affect training batches or RNG state!
2. **Shard, Checkpoint/Resume, Reader Cache & Merge (`remapkv/phase2_experiment.py`)**:
   - Keep ALL existing CLI flags, output formats, and tests 100% intact.
   - Add optional flags:
     - `--shard-out <path.json>`: When running a single `(regime, seed, arm)` shard (or subset), write a self-contained shard JSON containing `run_type`, `regime`, `arguments`, `hardware`, `torch_version`, `reader_warmups`, `runs`, `complete=True`.
     - `--reader-cache-dir <dir>`: Cache verified Stage C1 / C1B `(state_dict, report)` to `<dir>/reader_{joint|copy}_seed{seed}.pt` using atomic write (`.tmp` + rename + file lock or unique temp rename) so parallel arm shards for the same seed skip redundant Stage C1B warmups while STILL running `shared_reader_sha256` verification on load!
     - `--ckpt-dir <dir>`, `--ckpt-every <int>` (default `500`), `--resume-from <path_or_dir>`: Save atomic training checkpoint `<ckpt_dir>/ckpt_{regime}_{arm}_seed{seed}.pt` containing `step`, `model_state`, `optimizer_state`, `scheduler_state`, `history`, `initial_metrics`, `shared_reader_sha256`, `torch_rng_state`, `cuda_rng_state`, `elapsed_seconds`. On `--resume-from`, restore exact state and continue from `step` (if shard output already exists and is complete, exit 0 cleanly!).
     - `--merge-shards <path_or_glob>` + `--merged-out <path.json>`: Load all matching shard JSONs, validate consistent protocol/arguments/regime/reader hashes and zero duplicate `(seed, arm)`, assemble canonical `pilot`/`confirmation` JSON, recompute `gate2(...)` from scratch (and verify `--prior-4k` if supplied), and save atomically!
     - Emit clean progress lines during `train()` every 50 steps (and at final step): `SCHEDULEURM_PROGRESS: <step>/<total_steps> arm=<arm> seed=<seed> loss=<loss:.4f>` so `scheduler.py` parses live ETA cleanly!
3. **Cluster Scripts**:
   - `remapkv/scripts/cluster_env.sh` (`chmod +x`): Resolves best Python `>= 3.10` with CUDA PyTorch (`$HOME/envs/remapkv/bin/python` -> `$HOME/miniconda3/envs/csbapr/bin/python` -> `/usr/bin/python3`), auto-exports `CC=/home/erzhu419/anaconda3/envs/LSTM-RL/bin/x86_64-conda-linux-gnu-gcc` when `command -v gcc` fails and that conda gcc exists, exports `PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1`, sets `PYTHONPATH` / `cd` to repo root, and `exec`s `"$PY" "$@"`.
   - `remapkv/scripts/build_pilot_manifest.py`: CLI tool that generates a JSONL manifest ready for `python3 ~/.claude/skills/scheduler/scheduler.py submit-jsonl` fanning out `(regime, seed, arm)` jobs (using POSIX `/home/erzhu419/mine_code/MEIS` paths, `--ckpt-dir`, `--resume-flag --resume-from`, `--result-dir`, `--local-result-dir`, `--signature`, and `--reader-cache-dir`).
   - `remapkv/scripts/bench_triton_speedup.py`: Benchmarks `A2, A3, A4, A7` at `4K B=4` (CUDAGraph train + eval) and `16K B=1` (train) with `REMAPKV_DISABLE_TRITON=1` vs Triton enabled, printing speedup factor and peak VRAM!

## 5. Required Verification Before Returning
Run ALL of the following and report exact measured numbers:
1. `pytest -q remapkv/tests/` (ALL existing 249 tests + ALL new tests in `remapkv/tests/test_triton_and_sharding.py` MUST PASS — zero skips on CUDA!).
2. Verify `sha256sum remapkv/phase2_benchmark.py` is STILL `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`.
3. Verify `git diff --stat` touches ONLY files in the whitelist above (ZERO edits to frozen MEIS v1 files!).
4. Run `/usr/bin/python3 remapkv/scripts/bench_triton_speedup.py` on local RTX 4060 and report exact before/after ms/step, speedup factor, and peak VRAM for `A2, A3, A4, A7` at both `4K B=4` and `16K B=1`!
5. Keep code clean, idiomatic, and readable. Do NOT commit (Neon will audit and commit).
