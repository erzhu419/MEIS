# Surgical Harness — MEIS v5 `W1B_ISOBYTE_K8D64` (`K=8, d_dir=64` Iso-Byte Directory)

You are implementing **`W1B_ISOBYTE_K8D64`** in `/home/erzhu419/mine_code/MEIS/.meis_v5_wt` (branch `meis-v5-hegel-attention`) strictly per the Turn-7 ruling (`workflow/04_meis_v5_arch/w1b_v5/03_web_turn7_reply.md`) and triage contract (`workflow/04_meis_v5_arch/w1b_isobyte_k8d64/00_triage_decision.md`).
Respond in **English**.

## Strict File Whitelist (EDIT/CREATE ONLY THESE 6 FILES)
1. `meis_v5/config.py`
2. `meis_v5/arms.py`
3. `meis_v5/train_w1b_isobyte_k8d64.py` (NEW)
4. `tests/v5/test_week1b_v3.py` (ONLY add `"page_directory_dim"` to `v3` omitted set in `test_legacy_checkpoint_configs_and_modules` — zero other changes!)
5. `tests/v5/test_week1b_v4.py` (ONLY add `"page_directory_dim"` to the `asdict(v3)` omitted set in `test_prototype_config_and_checkpoint_schemas` — zero other changes!)
6. `tests/v5/test_w1b_isobyte_k8d64.py` (NEW)

## Hard Anti-Drift Bans
- ZERO diff on `_binding_vectors`, `meis_v5/benchmarks/*`, `meis_v5/eval_regime_s.py`, `meis_v5/train_regime_s.py`, `meis_v5/train_week1b.py`, `meis_v5/train_week1b_v2.py`, `meis_v5/train_week1b_v3.py`, `meis_v5/train_week1b_v4.py`, `meis_v5/train_week1b_v5.py`, and frozen MEIS v1–v4 / `workflow/` archives.
- Keep ALL existing 133 tests in `tests/v5/` passing without breaking v1/v2/v3/v4/v5 checkpoint configs or `state_dict` schemas.
- Compute ALL directory projections, normalizations, vectorized `P @ w` margins, `logmeanexp`, and singleton CE strictly in **FP32** (`torch.autocast(..., enabled=False)`).
- Keep `_BALANCED_BINARY_PARTITIONS`, `_BALANCED_PROTO_INDEX`, and `_BALANCED_SIGNS` non-persistent (NEVER in `state_dict()`).
- Keep natural `conditional.detach()` diagnostics separate from gold-binding `address` supervision; keep `stages["bucket"]` with NO extra stage key.

## Exact Required Changes

### 1. `meis_v5/config.py`
- Add `page_directory_dim: int | None = None` to `ModelConfig`.
- In `__post_init__`:
  - If `self.page_directory_dim is not None`:
    - Raise `ValueError` if `self.page_directory_dim < 1`.
    - Require `self.page_directory_mode == "norm_additive"` (else `ValueError`).
- In `to_dict()`: add `v6_fields = ("page_directory_dim",)` to the default-omitted tuple loop `(v2_fields, v3_fields, v4_fields, v5_fields, v6_fields)` so v1/v2/v3/v4/v5 checkpoints keep identical saved dicts!

### 2. `meis_v5/arms.py`
- **Separate `directory_dim`**:
  - In `_MemoryReader.__init__`: when `arm == "c4_rtr" and cfg.page_directory_mode == "norm_additive"`:
    ```python
    dir_dim = cfg.address_dim if cfg.page_directory_dim is None else cfg.page_directory_dim
    self.page_key = nn.Linear(cfg.d_model, dir_dim, bias=False)
    self.q_bucket = nn.Linear(d, dir_dim, bias=False)
    self.page_log_tau = nn.Parameter(torch.tensor(log(cfg.page_directory_tau_init), dtype=torch.float32))
    ```
  - In `_build_page_summaries` (`k > 1` branch): replace hardcoded `self.cfg.address_dim` with `self.page_key.out_features` (Turn-7 requirement #1!). Also verify `self.page_key.out_features` is used cleanly wherever summary width is allocated.
- **Fast exact vectorized `K == t_limit` (`K=8`) exhaustive binary partition cache**:
  - Add `_BALANCED_BINARY_PARTITIONS: dict[tuple[int, str], Tensor] = {}`.
  - Add `_balanced_binary_matrix(page_size: int, device: torch.device) -> Tensor`: returns cached FP32 `P = 0.5 * (_balanced_sign_matrix(page_size, device) + 1.0)` (shape `[P, 2*B]`, entries `{0.0, 1.0}`, built under `with torch.inference_mode(False):`).
- **Exact vectorized `K == t_limit` path in `_exhaustive_margins_and_scores`**:
  - Inside `with torch.autocast(device.type, enabled=False):`:
    - When `k == t_limit` (e.g., `K=8, B=8` or tiny `K=4, B=4`):
      - Still canonicalize `live_canon = sorted(live_phys, key=lambda i: _proto_sort_key(family_id, records[i]))`, `t_canon = live_canon.index(live_phys[t_pos])`, compute FP32 `E`, `u`, `z = E @ u` (`[2*t_limit]`).
      - Compute:
        ```python
        P = _balanced_binary_matrix(t_limit, device)
        x = self._page_tau() * z
        shift = 0.5 * (x.max() + x.min())
        w = torch.exp(x - shift)
        left = P @ w
        right = (1.0 - P) @ w
        sign = 2.0 * P[:, t_canon] - 1.0
        margins = sign * (left.log() - right.log())
        return margins, z, t_canon
        ```
      - Note: `tau <= 64` and `z in [-1, 1]` implies `|x - shift| <= 64.0`, so `exp(x - shift)` never overflows or underflows in FP32!
    - Keep `k == 1` and `1 < k < t_limit` paths 100% unchanged!
- **Flat compressed-key control (`ablation == "flat_top8"`)**:
  - In `_resolve` inside the `if adaptive:` block when `len(pages) > 1`:
    - If `ablation == "flat_top8"`: requires `self.cfg.page_directory_mode == "norm_additive" and self.cfg.page_directory_num_prototypes == t_limit and len(live_phys) == 2 * t_limit` (else raise `ValueError`).
    - Compute the identical 16 FP32 singleton scores using `self.page_key` and `self.q_bucket(conditional.float())`, select the global top-`t_limit` indices directly (`top_idx = z.topk(t_limit).indices.tolist()`), set `terminals = tuple(live_phys[j] for j in top_idx)`, and record `extras["flat_top8_active"] = True` and `extras["flat_top8_indices"] = terminals`. Leave `bucket_index` unset or set `bucket_index = -1`? Better: keep `bucket_index` unset so page-level counters don't mix flat control with page routing, and let the fine reader + `NULL` + single authorized payload run identically!
  - Make sure `flat_top8` is NOT confused with `force_k16` or `no_binding` and runs strictly on public address tokens (`G0 == 0.0`).

### 3. `meis_v5/train_w1b_isobyte_k8d64.py` (NEW)
- Mirror `meis_v5/train_week1b_v5.py` cleanly, scoped strictly to single arm `ARMS = ("c4_rtr",)`.
- `SINGLETON_CE_SCALE = 16.0`, `SINGLETON_CE_WEIGHT = math.sqrt(2.0) / 15.0`.
- `build_isobyte_cfg(tiny: bool) -> ModelConfig`:
  - Full (`tiny=False`): `replace(build_v5_cfg(False), page_directory_num_prototypes=8, page_directory_dim=64)`.
  - Tiny (`tiny=True`): `replace(build_v5_cfg(True), page_directory_num_prototypes=4, page_directory_dim=16)` (preserves half of `address_dim=32` and `K == terminal_header_budget == 4`!).
- **Mandatory paired initialization helper `build_paired_isobyte_model(seed: int, tiny: bool, device: torch.device)`** (Turn-7 requirement #2!):
  - Construct `cfg_ref = replace(build_isobyte_cfg(tiny), page_directory_dim=None)` on CPU after seeding `random.seed(seed)`, `np.random.seed(seed)`, `torch.manual_seed(seed)` (and `torch.cuda.manual_seed_all(seed)` if CUDA).
  - Save `post_init_rng = _rng_state(device)` right after constructing `ref_model = build_model("c4_rtr", cfg_ref)` (matching `train_week1b_v5.py`'s exact CPU construction RNG order!).
  - Construct `model = build_model("c4_rtr", cfg_d64)` on CPU.
  - Copy ALL parameters from `ref_model.state_dict()`: for `"reader.page_key.weight"` and `"reader.q_bucket.weight"`, copy `ref_t[:d_dir]` (first `d_dir` output rows); for every other tensor, copy `ref_t` bitwise identically.
  - `del ref_model`, call `_restore_rng(post_init_rng, device)`, and return `model.to(device)`.
  - Only call `build_paired_isobyte_model` for fresh init (when `not args.resume_from`; resume overwrites weights and RNG from checkpoint as usual).
- Defaults: `--arm c4_rtr`, `--seed 501`, `--out-dir results_w1b_isobyte_k8d64`, `--ckpt-dir ckpts_w1b_isobyte_k8d64`, `--updates 512`, `--lr-total-updates 512`, `--eval-every 64,512`, `--dev-families 128`, `--dev-seed 202702`, `--microbatch-size 8`, `--gpu-sec-cap 1800.0`.
- Reuse `PILOT`, `_pilot_gates`, `_update`, `build_update_samples`, `_reader_metrics`, atomic saves, interrupted-eval safe checkpointing (`step > 0` guard), and `SCHEDULEURM_PROGRESS:` logging.

### 4. `tests/v5/test_week1b_v3.py` & `tests/v5/test_week1b_v4.py`
- ONLY add `"page_directory_dim"` to the legacy omission set in `test_legacy_checkpoint_configs_and_modules` (v3) and `test_prototype_config_and_checkpoint_schemas` (v4). Zero other changes!

### 5. `tests/v5/test_w1b_isobyte_k8d64.py` (NEW)
Deterministic CPU tests covering:
1. `ModelConfig` validation (`page_directory_dim=0` raises, `page_directory_dim=64` with `legacy` raises) and backward compatibility of v1/v2/v3/v4/v5 `to_dict()` / `state_dict()` (default `page_directory_dim=None` omitted).
2. Projection shapes on full config (`page_key: [64, 512]`, `q_bucket: [64, 128]`) and tiny config (`page_key: [16, 64]`, `q_bucket: [16, 32]`).
3. **Paired initialization verification**: construct `ref` (`d_dir=None`) and `paired` (`build_paired_isobyte_model(501, tiny=True, device=CPU)`), confirm:
   - `page_key.weight` equals `ref.page_key.weight[:16]` bitwise;
   - `q_bucket.weight` equals `ref.q_bucket.weight[:16]` bitwise;
   - ALL other parameters in `state_dict()` match bitwise (`torch.equal`);
   - Post-init `random.random()`, `np.random.rand()`, and `torch.rand(4)` match identically!
4. **Vectorized `P @ w` exact equivalence**: for BOTH `(b=8, K=8, d_dir=64)` (`[6435, 16]`) AND `(b=4, K=4, d_dir=16)` (`[35, 8]`), verify:
   - margins, `loss_exh`, `loss_sing`, and `stages["bucket"]` match explicit `_build_page_summaries`/`_score_pages` and indexed `logsumexp` reference (`atol <= 1e-5`, including under `bf16` autocast!);
   - FP64 analytical vs finite-difference gradient check wrt `z` and `tau` (`atol < 1e-6`), plus finite non-zero grads on `page_key.weight`, `q_bucket.weight`, `page_log_tau`;
   - extreme-logit safety test at `tau=64.0` with `z` spanning `[-1.0, +1.0]` (no NaN/Inf!);
   - `_BALANCED_BINARY_PARTITIONS` NOT in `state_dict()`.
5. **Worst-layout certificate unit check**: verify exact `C > 0 <=> all 6,435 balanced partitions succeed` on synthetic positive and boundary `z` vectors (both `C > 0` and `C <= 0` cases).
6. **`flat_top8` control check**: uses identical 16 singleton scores, selects global top-8 public headers, passes `G0 == 0.0` (payload-blind!), leaves `bucket_index` absent, and preserves `forward_eval_batch` / `forward_sample` parity.
7. **Tiny CPU resume smoke test** on `train_w1b_isobyte_k8d64.py` (`updates=1` -> `--resume-from` -> `updates=2`, verifying `page_directory_dim == 16`, `page_directory_num_prototypes == 4`, `gpu_sec_cap == 1800.0`, `SCHEDULEURM_PROGRESS:`).

## Verification & Report
- Run `python3 -m py_compile` on all 6 files only (DO NOT run `pytest` locally; it will be dispatched to `jtl311linux` via `scheduleurm`).
- Confirm `git diff --stat` touches ONLY the 6 whitelisted files and zero diff on frozen paths.
- Summarize every edit concisely.
