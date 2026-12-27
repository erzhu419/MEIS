# Neon Surgical Fix Harness — Triton 3.1.0 Eval Bug + Tier-L Audit P0/P1 Resolution

**Response Language**: Respond strictly in English.

## 1. Context
Our local RTX 4060 build passed 292/292 tests with huge speedups (`5.3×` at 4K, `133×` at 16K on 4060; `8.3×` at 4K, `107×` at 16K on RTX 3080 Ti; `7.1×` at 4K, `81×` at 16K on RTX 2080). However, real remote-GPU testing on `jtl110gpu2` / `jtl311linux` (`PyTorch 2.5.1+cu121 / Triton 3.1.0`) and our independent `read-only` Tier-L audit (`workflow/03_diagnosis/batch_003_stage4b/33_perf_cluster_audit_report.md`) uncovered **1 real Triton 3.1.0 compiler bug** and **6 P0 + 6 accepted P1 + 1 P2 findings**.

Fix ALL accepted items cleanly in this single pass, add targeted regression tests for EVERY single one, and verify `pytest -q remapkv/tests/` passes 100% locally. Do NOT commit (Neon will verify on remote GPUs, run read-only confirmation, and commit).

## 2. Hard Constraints (UNCHANGED)
- ZERO changes to frozen MEIS v1 dirs, `remapkv/phase2_benchmark.py` (SHA-256 `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`), or existing tests (`test_gate0_math.py`, `test_benchmark_phase1.py`, `test_phase2.py`).
- Keep ALL `tl.dot` calls at `allow_tf32=False` (IEEE FP32).
- Keep all speedups intact (do NOT degrade 4K or 16K Triton latency).

## 3. Exact Fixes Required (Allowed File Whitelist: `remapkv/triton_scans.py`, `remapkv/phase2_experiment.py`, `remapkv/scripts/cluster_env.sh`, `remapkv/scripts/build_pilot_manifest.py`, `remapkv/tests/test_triton_and_sharding.py`)

### Fix 1 (P0-REMOTE — Triton 3.1.0 `_editable_fwd` Loop-Carried `dirty` Miscompilation)
- **Root cause verified on `jtl110gpu` / `jtl110gpu2` / `jtl311linux` (`Triton 3.1.0`)**: In `_editable_fwd` (`remapkv/triton_scans.py:147–196`), when `TRAIN=False`, Triton 3.1.0 miscompiles the loop-carried boolean `dirty` across `for c in range(N):` (skipping or corrupting `inv = _gram_inverse(g, D)` starting at chunk 1, producing `0.73` error on `G` and `0.08` on `Read/Logits`).
- **Verified bitwise-exact fix (`0.000e+00` error on `jtl110gpu`!)**: Remove the loop-carried `dirty` variable completely:
  - Before `for c in range(N):`:
    ```python
    inv = (d[:, None] == d[None, :]).to(tl.float32)
    if tl.sum(tl.sum(tl.abs(g), 1), 0) != 0.:
        inv = _gram_inverse(g, D)
    ```
  - Inside `for c in range(N):`: compute `y = tl.dot(k, inv, allow_tf32=False)` directly (no `if dirty:` at top of loop!), and inside the single `if tl.max(alpha, 0) > 0.:` block after `g += ...`, refresh:
    ```python
    if c + 1 < N:
        inv = _gram_inverse(g, D)
    ```
- Add a regression test comparing `editable_chunk_scan` under `torch.no_grad()` (`TRAIN=False`, both `return_M_history=False` and `True`) vs `TRAIN=True` and vs PyTorch reference on multi-chunk active inputs (`L=512`, `C=16`).

### Fix 2 (P0-1 + P1-2 — Frobenius Projection Forward/Backward Boundary + `max_frob_norm <= 0` Guard)
- Validate `max_frob_norm > 0` in `editable_chunk_scan` (raise `ValueError` if `max_frob_norm <= 0` — fixes P1-2!).
- In `_editable_fwd`:
  - Preserve exact bitwise no-op on `(M, G)` when `all(alpha == 0)` AND `||M||_F <= RADIUS`; if `all(alpha == 0)` AND `||M||_F > RADIUS` (e.g., an out-of-ball incoming `M0`), apply `frobenius_project` to match `core.py:_finish_write` and `test_gate0_math.py:206–215`!
  - Save the pre-projection norm (or a flag `proj_active = norm >= RADIUS`, plus `scale = RADIUS / norm`) so in `_editable_bwd`, the radial-projection backward applies whenever **`norm >= RADIUS`** (matching PyTorch's `clamp_max(1)` equality derivative at `norm == RADIUS`, including inactive chunks that projected an out-of-ball incoming `M`!).
- Add the exact auditor counterexample (`D=16, C=4, M=diag(15, 5, 2, 1, 1, 0, ...)`, exact radius 16 AND incoming `M[0,0]=32` inactive chunk, plus `max_frob_norm=0` ValueError) to `test_triton_and_sharding.py`.

### Fix 3 (P0-2 — Gram Support Upper-Bound Derivative)
- In `_editable_bwd` (`remapkv/triton_scans.py:276–282`): match PyTorch's `raw.clamp_min(0).minimum(norm_sq)` derivative across ALL regions:
  - `raw < 0`: `0` to `raw`, `0` to `norm_sq`
  - `0 <= raw < norm_sq`: full `ds` to `raw` (`dG += (ds * y)^T @ y`, `dK += 2 * ds * (k - y)`)
  - `raw == norm_sq` (tie, `raw >= 0`): PyTorch `minimum` splits 50/50 (`0.5 * ds` to `raw`, `0.5 * ds` to `norm_sq`, i.e., `dG += (0.5 * ds * y)^T @ y`, `dK += ds * (k - y) + ds * k = ds * (2*k - y)`)
  - `raw > norm_sq`: full `ds` to `norm_sq` (`dK += 2 * ds * k`, `0` to `dG`)!
  (Double-check PyTorch's exact `minimum` subgradient on `(raw, norm_sq)` at equality in Python so it matches `torch.minimum` bit-for-bit!)
- Add the auditor's `G0 = 1e9 * I` unit-key counterexample to `test_triton_and_sharding.py`.

### Fix 4 (P0-3 — Innovation Clamp Backward at FP32 Rounding Boundary)
- In `_editable_bwd` (`remapkv/triton_scans.py:280–287`): compute `raw_inn = 0.5 * (1. - cos)` and mask `dcos` with `ok & (raw_inn >= 0.) & (raw_inn <= 1.)` (matching `core.py:173`'s `(0.5 * (1 - cosine)).clamp(0, 1)`!) instead of `tl.abs(cos) <= 1.`.
- Add the auditor's `pred=(1e-6, 5e-7, 0, ...)`, `v=(-0.89429009, -0.44748789, 0, ...)` counterexample to `test_triton_and_sharding.py`.

### Fix 5 (P0-4, P0-5, P0-6, P1-3, P1-4 — Ledger/Merger/Reader/Checkpoint Integrity Hardening in `remapkv/phase2_experiment.py`)
- **P0-4 (`_validate_shard` & `gate2` / merger evidence reconciliation)**:
  - Verify `primary["pair_count"] == eval_pairs` (when `eval_pairs` is declared) and reconcile `paired_page_hits`, `paired_copy_hits`, `paired_both_correct`, `paired_pages_both_correct`, `conditional_copy_given_paired_pages`, and `paired_outcomes` (length == `pair_count`, digit counts match `paired_page_hits` and `paired_copy_hits`!). Update the test shard helper `_shard()` in `test_triton_and_sharding.py` to populate consistent counts/outcomes AND add regression tests proving contradictory or under-counted shards are rejected!
- **P0-5 (`load_prior` & `complete` marker)**:
  - Make monolithic `phase2_experiment.py` write `"complete": False` during intermediate saves and `"complete": True` only after all seeds & arms finish!
  - In `load_prior()`: ALWAYS require `prior.get("complete") is True` and validate `prior` through `_validate_shard` / full cross-length consistency checks (`architecture`, `optimizer`, `dtype`, `conventions`, and per-seed `torch_version` + `hardware` match across 4K and 16K, and seed set exact match with `arguments["seeds"]`!). Add regression tests for incompatible optimizer/dtype/architecture and incomplete/unmarked 4K ledgers.
- **P0-6 (`_valid_reader_check` for Stage C1B joint reader)**:
  - Independently verify `step0_transfer` for all 5 required arms (`"A0", "A2", "A3", "A4", "A7"`): each arm entry must exist, have `remote_copy_exact >= 0.995`, and have `shared_reader_sha256 == check["shared_reader_sha256"]`! Update test fixtures and add regression tests for missing/failing/mismatched `step0_transfer`.
- **P1-3 (Checkpoint runtime identity)**:
  - Include `hardware` (GPU name or `"cpu"`), `torch_version`, `triton_version`, and `triton_disabled` (`os.environ.get("REMAPKV_DISABLE_TRITON") == "1"`) in checkpoint identity validation so a mid-arm restart cannot silently switch numerical execution backend or GPU model.
- **P1-4 (`merge_shards` completeness check)**:
  - Do NOT mark a merged confirmation ledger `"complete": True` if fewer than 5 seeds or missing any required serial arm (`A2, A3, A4, A7`) — or for pilots, fewer than 3 seeds! Accept optional `--expected-seeds` / `--expected-arms` on `--merge-shards` and compute `complete` strictly against expected requirements (`len(seeds) >= 5 and set(serial) <= set(arms)` for confirmation; `len(seeds) >= 3` for pilot; all `(seed, arm)` cells present).

### Fix 6 (P1-5, P1-6, P1-7, P2-1 — Scheduler Progress Format, Path Hygiene, Cluster Probe & Bitwise G Test)
- **P1-5 (`SCHEDULEURM_PROGRESS` exact parser compatibility)**:
  - Read `/home/erzhu419/.claude/skills/scheduler/eta_tracker.py` around `SCHEDULEURM_PROGRESS` (lines ~2240–2270 and ~2400–2430) to see the EXACT JSON schema expected by `eta_tracker.parse_progress` and `eta_tracker.parse_progress_observation`!
  - Emit that exact valid `SCHEDULEURM_PROGRESS <json>` line in `train()` and verify in `test_triton_and_sharding.py` (when `eta_tracker.py` is present or via JSON schema check) that `step`, `total`, and fraction parse cleanly!
- **P1-6 (`build_pilot_manifest.py`)**:
  - Format `local_loss_weight` without `:g` rounding collisions (e.g., exact decimal / `f"{w:.12g}"` or `format(w, ".17g")` / exact repr stripped of trailing `.0` -> `1` vs `1.000001`), and exclude `*.tmp` / `*.lock` in `stage_excludes` when `reader_cache_dir` is inside `PACKAGE` outside `runs/`.
- **P1-7 (`remapkv/scripts/cluster_env.sh`)**:
  - Update the interpreter probe to verify `sys.version_info >= (3, 10)`, `torch.cuda.is_available()`, `hasattr(torch.nn, "RMSNorm")`, `import triton, scipy, tqdm` (keep the priority order starting with `$HOME/scheduleurm_work/conda_envs/csbapr-gpu-py310/bin/python` and `$HOME/.venvs/scheduleurm-torch-bench/bin/python`!).
- **P2-1 (`test_triton_and_sharding.py`)**:
  - Initialize a `-0.0` entry in `g[1]` too and assert `torch.equal(fused[1][1].view(torch.int32), g[1].view(torch.int32))`.
- *(Note: P1-1 — FP32 `decay=1e-6` cancellation — is intentionally deferred/accepted as normal FP32 behavior matching PyTorch reference; do NOT touch GDN decay math unless clearly beneficial.)*

## 4. Required Verification Before Returning
1. Run `pytest -q remapkv/tests/` on local CUDA GPU — ALL existing 249 tests + ALL new & regression tests MUST PASS (0 failed, 0 skipped).
2. Confirm `eta_tracker.parse_progress` parses the emitted `SCHEDULEURM_PROGRESS` line directly using `/home/erzhu419/.claude/skills/scheduler/eta_tracker.py`.
3. Re-run `/usr/bin/python3 remapkv/scripts/bench_triton_speedup.py --arms A4 --seq-len 4096 --steps 5` to verify zero speedup regression.
4. Confirm `sha256sum remapkv/phase2_benchmark.py` is unchanged (`c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`) and `git diff --name-only` stays strictly inside the whitelist.
