# Surgical Harness — MEIS v5 Week-1b-v5 (`c4_rtr` `K=4` + Singleton CE Anchor)

You are implementing **Week-1b-v5** (final objective-repair pilot) in `/home/erzhu419/mine_code/MEIS/.meis_v5_wt` (branch `meis-v5-hegel-attention`) strictly per the Turn-6 ruling (`workflow/04_meis_v5_arch/w1b_v4/03_web_turn6_reply.md`) and triage contract (`workflow/04_meis_v5_arch/w1b_v5/00_triage_decision.md`).
Respond in **English**.

## Strict File Whitelist (EDIT/CREATE ONLY THESE 6 FILES)
1. `meis_v5/config.py`
2. `meis_v5/arms.py`
3. `meis_v5/train_week1b_v5.py` (NEW)
4. `tests/v5/test_week1b_v3.py` (ONLY add `"page_directory_singleton_ce_weight"` and `"page_directory_singleton_ce_scale"` to `v3` omitted set in `test_legacy_checkpoint_configs_and_modules` — zero other changes!)
5. `tests/v5/test_week1b_v4.py` (ONLY update the exact `asdict(v3)` omitted set in `test_prototype_config_and_checkpoint_schemas` — zero other changes!)
6. `tests/v5/test_week1b_v5.py` (NEW)

## Hard Anti-Drift Bans
- ZERO diff on `_binding_vectors`, `meis_v5/benchmarks/*`, `meis_v5/eval_regime_s.py`, `meis_v5/train_regime_s.py`, `meis_v5/train_week1b.py`, `meis_v5/train_week1b_v2.py`, `meis_v5/train_week1b_v3.py`, `meis_v5/train_week1b_v4.py`, and frozen MEIS v1–v4 / `workflow/` archives.
- Keep ALL existing 125 tests in `tests/v5/` passing without breaking v1/v2/v3/v4 checkpoint configs, `state_dict` schemas, or monkeypatch signatures.
- Compute `loss_exh`, `loss_sing`, and `stages["bucket"]` strictly in **FP32** (`torch.autocast(..., enabled=False)`).
- Insert the singleton CE anchor **strictly inside `stages["bucket"]`** — NEVER add another stage key to `stages` (that would alter binding/terminal relative weights!).
- Reuse the exact same `E, u, z, t_canon` from the exhaustive scorer. Keep natural `conditional.detach()` diagnostics (`exhaustive_dir_acc`, `exhaustive_dir_mean_margin`) strictly separate from gold-binding `address` supervision, and leave all inference (`eval_only=True`) paths completely untouched.

## Exact Required Changes

### 1. `meis_v5/config.py`
- Add to `ModelConfig`:
  - `page_directory_singleton_ce_weight: float = 0.0`
  - `page_directory_singleton_ce_scale: float = 16.0`
- In `__post_init__`:
  - Raise `ValueError` if `self.page_directory_singleton_ce_weight < 0.0` or `self.page_directory_singleton_ce_scale <= 0.0`.
  - If `self.page_directory_singleton_ce_weight > 0.0`: require `self.page_directory_mode == "norm_additive"` and `self.page_directory_supervision == "exhaustive_balanced"`.
- In `to_dict()`: add `v5_fields = ("page_directory_singleton_ce_weight", "page_directory_singleton_ce_scale")` to the default-omitted tuple loop `(v2_fields, v3_fields, v4_fields, v5_fields)` so v1/v2/v3/v4 checkpoints keep identical saved dicts!

### 2. `meis_v5/arms.py`
- Add `_exhaustive_margins_and_scores(self, live_phys, t_pos, records, embedding, address, t_limit, *, family_id: str = "") -> tuple[Tensor, Tensor, int]` returning `(margins, z, t_canon)` computed inside `with torch.autocast(device.type, enabled=False):`:
  - For `K == 1`: keep exact existing `live_phys` ordering, `z = E @ u`, `S = _balanced_sign_matrix(t_limit, device)`, `margins = ((self._page_tau() / sqrt(t_limit)) * (S @ z)) * S[:, t_pos]`, return `(margins, z, t_pos)`.
  - For `K > 1`: canonicalize `live_canon = sorted(live_phys, key=lambda i: _proto_sort_key(family_id, records[i]))`, `t_canon = live_canon.index(live_phys[t_pos])`, compute exact indexed `margins` exactly as before, return `(margins, z, t_canon)`.
- Make `_exhaustive_margins(...)` simply return `self._exhaustive_margins_and_scores(live_phys, t_pos, records, embedding, address, t_limit, family_id=family_id)[0]`.
- In `_resolve`, inside the exhaustive `stages["bucket"]` block:
  - Call `margins, z_gold, t_canon = self._exhaustive_margins_and_scores(live_phys, gold_positions[0], records, embedding, address, t_limit, family_id=sample.family_id)`.
  - Inside `with torch.autocast(embedding.weight.device.type, enabled=False):`:
    ```python
    loss_exh = F.softplus(-margins.float()).mean()
    w_sing = self.cfg.page_directory_singleton_ce_weight
    if w_sing > 0.0:
        scale = self.cfg.page_directory_singleton_ce_scale
        loss_sing = F.cross_entropy(
            (scale * z_gold.float()).unsqueeze(0),
            torch.tensor([t_canon], dtype=torch.long, device=z_gold.device),
        )
        stages["bucket"] = loss_exh + w_sing * loss_sing
        extras["dir_exh_softplus"] = float(loss_exh.detach().item())
        extras["dir_sing_ce"] = float(loss_sing.detach().item())
    else:
        stages["bucket"] = loss_exh
    ```
  - Preserve natural `conditional.detach()` computation for `extras["exhaustive_dir_acc"]` and `extras["exhaustive_dir_mean_margin"]` verbatim.

### 3. `meis_v5/train_week1b_v5.py` (NEW)
- Mirror `meis_v5/train_week1b_v4.py` cleanly, scoped strictly to single arm `ARMS = ("c4_rtr",)`.
- Constants:
  - `SINGLETON_CE_SCALE = 16.0`
  - `SINGLETON_CE_WEIGHT = math.sqrt(2.0) / 15.0`
- `build_v5_cfg(tiny: bool) -> ModelConfig`: `replace(build_v4_cfg(tiny), page_directory_singleton_ce_weight=SINGLETON_CE_WEIGHT, page_directory_singleton_ce_scale=SINGLETON_CE_SCALE)`.
- Defaults: `--arm c4_rtr` (default `"c4_rtr"`, choices `ARMS`), `--seed 501`, `--out-dir results_w1b_v5`, `--ckpt-dir ckpts_w1b_v5`, `--updates 512`, `--lr-total-updates 512`, `--eval-every 64,512`, `--dev-families 128`, `--dev-seed 202702`, `--microbatch-size 8`, `--gpu-sec-cap 1800.0`.
- Reuse `PILOT`, `_pilot_gates`, `_update`, `build_update_samples` from `.train_week1b`, `_reader_metrics` from `.train_week1b_v3`, and `_atomic_save`, `_restore_rng`, `_rng_state`, `_sample_gpu`, `learning_rate` from `.train_regime_s`.
- Also guard interrupted-eval startup recovery with `if meta["step"] > 0 and meta["step"] in args.eval_steps and meta.get("last_dev_step") != meta["step"]:` (cleanly fixing the harmless v4 P2 note on `--eval-every 0`).

### 4. `tests/v5/test_week1b_v3.py` & `tests/v5/test_week1b_v4.py`
- ONLY update the legacy omission sets in `test_legacy_checkpoint_configs_and_modules` (v3) and `test_prototype_config_and_checkpoint_schemas` (v4) to omit `"page_directory_singleton_ce_weight"` and `"page_directory_singleton_ce_scale"`. Zero other edits!

### 5. `tests/v5/test_week1b_v5.py` (NEW)
Deterministic CPU tests covering:
1. `ModelConfig` v5 validation (`w < 0`, `scale <= 0`, `w > 0` with `legacy` or `single` raise `ValueError`) and backward compatibility of v1/v2/v3/v4 `to_dict()` / `state_dict()`.
2. Exact FP32 combined-loss equivalence (`loss_exh + (sqrt(2)/15) * loss_sing(scale=16)`) against independent explicit calculation on `(b=8, K=4)`, `(b=4, K=4)`, and `(b=8, K=1)` (confirming Week-1c `c4_rtr_K1` compatibility!), asserting `set(stages.keys())` has NO extra stage key beyond `bind`/`bucket`/`terminal`.
3. Tied-logit analytical target-gradient magnitude check (`sqrt(2) + sqrt(2) = 2*sqrt(2)` at `tau=16, scale=16, K=4`) AND FP64 finite-difference gradient check wrt `z` and `tau` (`atol < 1e-6`), plus finite non-zero gradients on `page_key.weight`, `q_bucket.weight`, `page_log_tau`.
4. Under `bf16` autocast, confirm `stages["bucket"]` is FP32 and matches pure FP32.
5. Zero payload/label leakage (`G0 == 0.0`, `eval_only=True` unaffected by singleton CE weight, natural `exhaustive_dir_acc` separated from gold-binding `address`).
6. Tiny CPU resume smoke test on `train_week1b_v5.py` (`updates=1` -> `--resume-from` -> `updates=2`, verifying `page_directory_singleton_ce_weight == pytest.approx(math.sqrt(2)/15)`, `gpu_sec_cap == 1800.0`, and `SCHEDULEURM_PROGRESS:`).

## Verification & Report
- Run `python3 -m py_compile` on all 6 files only (DO NOT run `pytest` locally; it will be dispatched to `jtl311linux` via `scheduleurm`).
- Confirm `git diff --stat` touches ONLY the 6 whitelisted files and zero diff on frozen paths.
- Summarize every edit concisely.
