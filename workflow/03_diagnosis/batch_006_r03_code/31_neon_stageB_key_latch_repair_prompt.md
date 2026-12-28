# Neon Surgical Harness Contract — Turn-11 Stage B Diagnosis-Driven Repair (Causal Subject Key-Latch + Warmup)

Please respond strictly in **English**.

## Diagnosis From Stage B Canary 1 (`seed 81`, `stageB_s81_b1_remapkv.json` & `b2_baselines.json`)
The Turn-11 §3.3 4-cut state diagnostic isolated the exact failure mechanism with zero ambiguity:
- On `a4_wy`: `target_paired = 66.4%` (`rev = 87.5%`, `redir = 79.7%`, `fix_ret = 100%`, `rer_ret = 100%`, 16K ZS `59.4%`), **YET**:
  - `M_I -> M_B`: `49% -> 49%` (`m_U = -0.36 -> -0.36`; **ZERO** filler erasure at 4K or 16K!).
  - **`M_B -> M_D`: `49% -> 12%` (`m_U = -0.36 -> -1.65`)** -> **100% pure binding collision!**
  - `M_D -> M_F`: `12% -> 12%` (`m_U = -1.65 -> -1.65`; **ZERO** post-directive filler erasure!).
  - `J4 = 0.0%` and `crossed_both = 0.0%` (matching `query_blind = 45.3% target, J4 = 0.0%, crossed = 0.0%`).
- **Root Cause**: Write keys `k_t = W_ent(h_12[t])` were evaluated at the **vault token** (`"Space"` / `"Mount"`), whose layer-12 hidden state is dominated by the vault token rather than the **project entity token** (`"Brass"` / `"Crystal"`) that appeared 3–5 tokens earlier in the clause. Because `W_ent(h_12["Space"])` does not match `W_ent(h_12_question["Brass"])` zero-shot on unseen `dev` projects, `k_t` collapsed to a single constant slot key (`M_I = 50%` coin flip, overwritten at `M_D`).
- **Secondary Finding**: `init_bias = -4.5` (`alpha_0 = 0.011`) + un-warmed `lambda_sparse = 0.01` strangled `a4_innov` and `a2_gdn` on the `val_ce = 2.77` plateau on seed 81, and `best_val` broke `val_joint4 == 0.0` ties by taking step 250 instead of lowest `val_ce`.

## Strict File Whitelist (DO NOT TOUCH ANY FROZEN FILES)
Only edit:
1. `remapkv/regime2/nope_router.py`
2. `remapkv/regime2/nope_router_runner.py`
3. `remapkv/tests/test_nope_router.py`

Verify all 5 frozen SHA-256 hashes remain untouched (`core.py`, `phase2_benchmark.py`, `rope_adapter.py`, `stage0a_benchmark.py`, `stage0a_runner.py`).

## Exact Required Changes

### 1. Arm-Symmetric Causal Subject Key-Latch (`remapkv/regime2/nope_router.py`)
Add an opt-in (default `True`) **`key_latch: bool = True`** option to `NoPEPageRouter` (and CLI `--key-latch / --no-key-latch` in `nope_router_runner.py`, default `True`):
- Add two small shared writer modules inside `SHARED_PREFIXES` (constructed in identical order across ALL arms before arm-specific modules so `shared_init_sha256` stays bitwise identical across all 7 arms!):
  - `self.latch_net = nn.Sequential(nn.Linear(hidden, 32, bias=False), nn.SiLU(), nn.Linear(32, 1, bias=False))`
  - `self.latch_bias = nn.Parameter(torch.tensor(-2.0))` *(initial $\lambda_0 \approx 0.12$: holds an entity key cleanly across ~8 tokens in a clause, while allowing SGD to push $\lambda \to 1$ on project entity tokens and $\lambda \to 0$ on verbs/containers/vaults!)*
- Define exact **100% causal** helper `causal_key_latch(e_raw: Tensor, lam: Tensor, c_init: Tensor | None = None) -> tuple[Tensor, Tensor]`:
  - Given `e_raw` of shape `(B, T, D)` (`W_ent(h) + k_res(h)`) and `lam` of shape `(B, T)` in `(0, 1)`, compute strictly causal recurrence:
    $$c_t = (1 - \lambda_t) c_{t-1} + \lambda_t e_t, \qquad c_0 = 0 \text{ (or } c_{\text{init}}\text{)}$$
  - **CRITICAL SPEED & PRECISION**: Implement `causal_key_latch` fast and vectorizable across chunks of size `C = 64` (NO slow 4,096-step Python loop!):
    - Within each chunk of length `c <= 64`, let `one_m_lam = (1 - lam).clamp_min(1e-6)` and compute in FP64 (then cast back to input dtype, zero precision loss!):
      - `log_keep = one_m_lam.log()`
      - Exact chunk recurrence using lower-triangular decay matrix `L_{t, s} = exp(cumsum(log_keep)[t] - cumsum(log_keep)[s])` for `s <= t` (only `64 x 64` matmul — takes `< 0.1 ms` on GPU!!):
        $$c_t = \left(\prod_{j=1}^t (1 - \lambda_j)\right) c_{\text{prev}} + \sum_{s=1}^t \left(\prod_{j=s+1}^t (1 - \lambda_j)\right) (\lambda_s e_s)$$
      - Carry `c_prev = c[:, -1]` cleanly to the next chunk!
    - Verify via FP64 unit test against a chronological loop (`max_abs_err < 1e-12` forward & backward)!
- **Strict Causality Across State Cuts (`build_state_with_cuts`)**:
  - Because `causal_key_latch` is strictly causal token-by-token, computing `c_all` once over `0..T` BEFORE chunking `(M, G)` guarantees `c_all[:, :cut]` depends **ONLY** on tokens `< cut`! (Verify with a post-cut token mutation test proving `0.0` bitwise change in `M_I`, `M_B`, `M_D`!)
- **Arm Symmetry**:
  - ALL stateful arms (`a4_wy`, `a4_innov`, `a2_gdn`, `a3_residual`, `slot_memory`, and `query_blind`) use the **EXACT SAME** `causal_key_latch` when `key_latch=True` (so `k_t = signed_norm(c_t)` instead of `signed_norm(e_t)`).
  - For `c0_static`, `M = 0` unchanged (still constructs `latch_net/latch_bias` in shared block for clean `shared_init_sha256` matching, or keeps exact shared param layout!).
  - When `key_latch=False`, reverts identically to previous behavior `k_t = signed_norm(e_t)`.
- **Diagnostics**: Also return/log mean `latch` rate (`lam`) on project entity tokens vs vault tokens vs post-directive filler if available (or `latch_init_page`, `latch_directive`, `latch_post_filler`)!

### 2. Sparsity Warmup, Default `init_bias`, & `best_val` Tie-Breaking (`remapkv/regime2/nope_router_runner.py`)
1. Change default `--init-bias` from `-4.5` to `-3.0` (`alpha_0 ≈ 0.047`, preventing dead-gate plateau stalls on `a4_innov` and `a2_gdn`, identically across all arms!).
2. Add `--sparse-warmup-steps` (default `250`): effective sparsity weight at 0-based `step` is `lambda_sparse * min(1.0, (step + 1) / max(1, sparse_warmup_steps))` (or `lambda_sparse` if `sparse_warmup_steps == 0`), applied identically across all stateful arms, recorded in `settings`!
3. Fix `best_val` checkpoint selection tie-breaking in `nope_router_runner.py`:
   - Select best validation checkpoint by tuple `(val_joint4, -val_ce)` (higher `val_joint4` first, breaking ties by LOWER `val_ce`!) so a `val_joint4 == 0.0` tie never picks step 250 (`val_ce = 2.785`) over step 1750 (`val_ce = 1.646`)!
4. Add `--key-latch / --no-key-latch` (default `True`), recorded in `settings`.

### 3. Tests (`remapkv/tests/test_nope_router.py`)
Add tests verifying:
1. `causal_key_latch` chunked vs sequential loop parity (`< 1e-12` FP64 forward & backward; `< 1e-5` FP32) including `lam -> 0` and `lam -> 1` extremes on CPU & CUDA!
2. Strict causal invariance of `build_state_with_cuts(..., key_latch=True)`: mutating any token `>= cut_pos` causes exact `0.0` change in `M_I`, `M_B`, `M_D`!
3. `shared_init_sha256` matches bitwise across all 7 arms with `key_latch=True`!
4. `best_val` tie-breaking prefers lower `val_ce` when `val_joint4` ties!
5. Run full `pytest -q remapkv/tests/test_nope_router.py remapkv/tests/test_gate0_math.py` (CPU & CUDA) — **100% PASS**, and confirm all 5 frozen file hashes unchanged!
