# Codex Wave 1 Surgical Harness — MEIS v5 Week-1c Core Implementation (`W01–W08`)

Repository: `/home/erzhu419/mine_code/MEIS/.meis_v5_wt` (branch `meis-v5-hegel-attention`).
Read `workflow/04_meis_v5_arch/week1c/00_week1c_triage_and_analysis_plan.md` first for the exact locked contract.

## Strict File Whitelist (EDIT/CREATE ONLY THESE 6 FILES — ZERO OTHER EDITS!)
1. `meis_v5/config.py`
2. `meis_v5/arms.py`
3. `meis_v5/data_mix.py`
4. `meis_v5/eval_regime_s.py`
5. `meis_v5/train_week1c.py` (NEW)
6. `tests/v5/test_week1c_core.py` (NEW)

## Hard Anti-Drift & Frozen-Boundary Ban
- **ZERO edits** to `remapkv/`, `hegelkv/`, `paper*/`, `phase*/`, `meis_v5/benchmarks/*`, `meis_v5/train_regime_s.py`, `meis_v5/train_week1b*.py`, `meis_v5/aggregate_regime_s.py`, or any existing `tests/v5/test_*.py` file.
- **Preserve 100% backwards compatibility** for all existing defaults, `ModelConfig.to_dict()` omission of default fields, and all 146 existing tests in `tests/v5/`.
- Do NOT touch or open confirmation split `seed=202705` anywhere in unit tests or defaults unless `--confirm-eval` is explicitly passed.

## Exact Required Changes

### 1. `meis_v5/config.py`
- Leave all existing constants, `SPECIAL_TOKENS`, `ALL_ARMS`, `ModelConfig`, `TrainConfig`, `SlotSpec`, `SLOTS_12`, `get_slot` untouched.
- Add:
  - `@dataclass(frozen=True) class Week1cConfigSpec: config_id: str; name: str; arm: str; role: str`
  - `@dataclass(frozen=True) class Week1cSlotSpec: slot_id: str; config_id: str; name: str; arm: str; seed: int; role: str`
  - `WEEK1C_CONFIGS: tuple[Week1cConfigSpec, ...]` with exact IDs `A0..A10`:
    - `("A0", "full_causal", "full_causal", "Matched dense reference")`
    - `("A1", "swa_256", "swa_256", "Sliding-window reference")`
    - `("A2", "local4_swa12", "local4_swa12", "Backbone continuity")`
    - `("A3", "c3_loglinear", "c3_loglinear", "Recurrent compression")`
    - `("A4", "c1_sparse", "c1_sparse", "Ordinary competing-value attention")`
    - `("A5", "c1_diff", "c1_diff", "Differential cancellation")`
    - `("A6", "direct_ptr", "direct_ptr", "Simultaneous single-payload access")`
    - `("A7", "c2_fixed", "c2_fixed", "Fixed-shortlist two-pass retrieval")`
    - `("A8", "c4_rtr_K1_D128", "c4_rtr", "Low-byte directory")`
    - `("A9", "c4_rtr_K4_D128", "c4_rtr", "Additive compression")`
    - `("A10", "c4_rtr_K8_D64", "c4_rtr", "Flagship dimension compression")`
  - `WEEK1C_SEEDS: tuple[int, ...] = (511, 512, 513)`
  - `WEEK1C_SLOTS_33: tuple[Week1cSlotSpec, ...]` with `slot_id = f"{c.config_id}_{c.name}_s{s}"` (assert 33 unique slot_ids!).
  - `WEEK1C_CONFIRM_TEXT_OFFSETS: dict[str, int] = {"fineweb_val": 131_072, "wikitext103_val": 131_072}`
  - `WEEK1C_LONG_PROBE_OFFSETS: dict[int, int] = {16384: 262_144, 32768: 327_680}`
  - `WEEK1C_EVAL_SEED: int = 202705`
  - `WEEK1C_TIMING_SEED: int = 202799`
  - `get_week1c_config(config_id: str) -> Week1cConfigSpec`
  - `build_week1c_cfg(config_id: str, tiny: bool = False) -> ModelConfig`:
    - `base = ModelConfig.tiny() if tiny else ModelConfig()`
    - `A0..A3`: return `base`
    - `A4..A7`: `replace(base, header_encoder_mode="rel_attn", role_specific_matching=True, gate_genuine_bindings=True)`
    - `A8`: `replace(base, header_encoder_mode="rel_attn", role_specific_matching=True, gate_genuine_bindings=True, page_directory_mode="norm_additive", page_directory_train_layout="random_balanced", page_directory_supervision="exhaustive_balanced", page_directory_tau_init=16.0, page_directory_tau_min=1.0, page_directory_tau_max=64.0, page_directory_num_prototypes=1, page_directory_dim=None, page_directory_singleton_ce_weight=math.sqrt(2.0)/15.0, page_directory_singleton_ce_scale=16.0)`
    - `A9`: same as `A8` with `page_directory_num_prototypes=2 if tiny else 4`
    - `A10`: same as `A8` with `page_directory_num_prototypes=4 if tiny else 8, page_directory_dim=16 if tiny else 64`

### 2. `meis_v5/arms.py`
1. **`_ValueAttention.forward`**:
   - When `self.diff_lambda is None` and `log_prior is not None`: compute exact FP32 attention so gradients flow cleanly through `log_prior` in BOTH FP32 and CUDA BF16 autocast:
     ```python
     with torch.autocast(query.device.type, enabled=False):
         scores = (q.float() @ k.float().transpose(-1, -2)) / sqrt(q.size(-1))
         scores = scores + log_prior.float()[..., None, None, :]
         alpha = _masked_log_probs(scores, eligible[..., None, None, :]).exp()
         y = alpha @ v.float()
     y = y.to(v.dtype)
     ```
   - Keep `self.diff_lambda is None and log_prior is None` using the exact existing `F.scaled_dot_product_attention` path!
2. **`_MemoryReader._build_page_summaries`**:
   - Add keyword `directory_bf16: bool = False`. When `True`, cast stored summary vectors to `.bfloat16()` (both `K==1` tensor return and `K>1` `_PageSummaries.vectors`). Note `_score_pages` must accumulate in FP32: compute `vectors.float() @ u` (or `summaries.float() @ u`).
3. **`_MemoryReader._resolve`**:
   - Apply `role_specific_matching` field penalty on ALL terminal distributions where `terminal and indices` (move above `if terminal and not competing:`), keeping `null` appended only when `not competing`.
   - Record `extras["terminal_shortlist_indices"] = terminals` right before computing `log_t` so callers can measure exact shortlist coverage on `f1_isolated`.
   - Add keyword `directory_bf16: bool = False`. Pass it to `_build_page_summaries`, and inside `ablation == "flat_top8"`, when `directory_bf16=True`, cast `E = E.bfloat16()` before `z = E.float() @ u`!
   - Also record `extras["directory_bf16"] = bool(directory_bf16)` whenever `adaptive and len(terminals) > t_limit` (or `flat_top8`).
4. **Native C1 competing-value F2 training (`W04`)**:
   - Add keyword `native_c1_f2: bool = False` to `_RegimeS.forward_train_batch` (and `structured` if needed).
   - Inside `forward_train_batch`: for each row, determine:
     `use_teacher = teacher_route and not (native_c1_f2 and self.arm in ("c1_sparse", "c1_diff") and row.sample.kind == "f2_interference")`
     Then `selected = self.reader._value_indices(memory, info, use_teacher)` and `prior = None if use_teacher else info["extras"].get("value_log_prior")`.
     Record `info["extras"]["train_payload_count"] = len(selected)` and `info["extras"]["train_used_log_prior"] = prior is not None`.
5. **Propagate `directory_bf16: bool = False`**:
   - Propagate through `_MemoryReader.structured`, `_RegimeS.forward_sample`, and `_RegimeS.forward_eval_batch` (support optional 4th tuple element `directory_bf16: bool` in `variants`, defaulting to `False` if tuple length is 2 or 3; include `directory_bf16` in the `seen` dedup key OR only share if `selected` AND `prior is None` AND same `directory_bf16` — note `selected` already reflects the resolved page!).

### 3. `meis_v5/data_mix.py` (`W07`)
- Extend `get_val_text_batches(self, split: str, seq_len: int, n_batches: int, *, start_offset: int = 0, forbid_wrap: bool = False) -> list[BatchSample]`:
  - If `forbid_wrap`: verify `start_offset >= 0` and `start_offset + n_batches * seq_len + 1 <= len(self._tokens[split])`; raise `ValueError` otherwise.
  - Return `[self._text(split, start_offset + i * seq_len, seq_len) for i in range(n_batches)]`.
- Add `val_span_manifest(self, split: str, seq_len: int, n_batches: int, *, start_offset: int = 0) -> dict`:
  - Validates `split in _TEXT[1:]` and `start_offset >= 0`, `n_batches >= 1`, `seq_len >= 1`.
  - Computes `total_tokens = len(self._tokens[split])`, `span_tokens = n_batches * seq_len + 1`, `end_offset = start_offset + span_tokens`, `wrapped = end_offset > total_tokens`.
  - If not wrapped, compute `sha256` of `np.ascontiguousarray(self._tokens[split][start_offset:end_offset]).tobytes()`, else compute `sha256` over the wrapped index slice `np.mod(np.arange(start_offset, end_offset), total_tokens)`.
  - Return `{"split": split, "start_offset": start_offset, "end_offset": end_offset, "seq_len": seq_len, "n_batches": n_batches, "span_tokens": span_tokens, "corpus_tokens": total_tokens, "wrapped": wrapped, "sha256": digest}`.

### 4. `meis_v5/eval_regime_s.py` (`W05`, `W06`, `W07`)
- Add opt-in kwargs to `evaluate_model`:
  `strict_na_unsupported: bool = False, text_val_offsets: dict[str, int] | None = None, long_probe_offsets: dict[int, int] | None = None, forbid_text_wrap: bool = False, directory_bf16: bool = False, skip_f1_depth3_4: bool = False, config_id: str | None = None`.
- Keep all existing callers 100% unchanged when defaults are used!
- `_text_eval`: accept `offsets: dict[str, int] | None = None, forbid_wrap: bool = False`. Pass `start_offset`/`forbid_wrap` into `get_val_text_batches` and record `result["text_span_manifest"][split] = mixer.val_span_manifest(...)`.
- `_long_probe`: accept `start_offset: int = 0, forbid_wrap: bool = False` and pass them to `get_val_text_batches`.
- `_binding`:
  - Pass `directory_bf16` via variant tuples if `True`.
  - Support `skip_f1_depth3_4=True` (skip depth-3/4 evaluation rows, leaving `depth3_4` cell `{"acc": None, "family_ids": [], "per_family": []}`).
  - When `strict_na_unsupported=True` and `(no_reader or arm in ("c1_sparse", "c1_diff", "direct_ptr"))`: set `no_binding_isolated` to `{"status": "N/A", "applicable": False, "acc": None, "family_ids": [], "per_family": []}` (do NOT populate with copied base accuracy!).
  - On `isolated_access`, for reader arms (`hasattr(model, "reader") and model.reader is not None`), compute `shortlist_hit_rate` and `em_given_shortlist_hit` using a single clean pass checking `out.extras.get("terminal_shortlist_indices")` (or `forward_sample` only on `isolated`? Wait: keep it fast! Better: add `terminal_shortlist_indices` OR compute on `isolated` in `forward_sample` — wait, `512` single `isolated` sequences take only ~1s total, OR simply keep `eval_regime_s` fast by adding an optional `return_shortlist` or computing `shortlist_hit` directly in `forward_eval_batch`? Actually cleanest & zero slowdown: in `_eval_variants_batch` leave the 5-tuple API untouched to preserve existing tests; add a tiny helper `_isolated_shortlist_stats(model, isolated, device, directory_bf16)` that runs ONLY when `not no_reader` and `isolated` is small or batches via `forward_sample` — actually even better, check `terminal_shortlist` inside `_RegimeS.forward_eval_batch`? No, changing return tuple breaks callers. Running `model.reader._resolve`? Too complex. Keep it simple: in `_binding`, compute `shortlist_hit_rate` for `c2_fixed`/`direct_ptr`/`c4_rtr` on `isolated` using `forward_sample` with `torch.inference_mode()`! On `512` tiny 24-record sequences, `forward_sample` takes ~2–3s; or skip during `quick_smoke`).
- `_interference`:
  - Propagate `directory_bf16` when `True`.
- `_revision`:
  - Propagate `directory_bf16` when `True`.
- `evaluate_model`:
  - When `strict_na_unsupported=True`:
    - For `f2_interference_controlled`: if `no_reader or c1_competing`, return `{"status": "N/A", "applicable": False, "reason": "no_single_record_oracle_route_intervention"}` (NEVER copy `f2`!).
    - For `ablations`: return `{"status": "N/A", "applicable": False, "acc": None, "family_ids": [], "per_family": []}` for unsupported cells:
      - `no_reader` (`A0..A3`): ALL 7 keys (`no_binding`, `oracle_route`, `force_k16`, `payload_budget_2`, `lww`, `no_quarantine`, `shuffle_proofs`).
      - `c1_competing` (`A4`, `A5`): `no_binding`, `force_k16`, `payload_budget_2`.
      - `direct_ptr` (`A6`): `no_binding`, `force_k16`.
      - `c2_fixed` (`A7`): `force_k16`.
      - `c4_rtr` (`A8..A10`): none (all 7 supported!).
  - Always attach `family_manifest`: dict with `split`, `eval_benchmark_seed`, `n_families`, and for each of `f1_std`, `f1_reord`, `f1_depth3_4`, `f1_isolated`, `f2`, `f3_typed`, `f3_learned`: `{"count": len(ids), "sha256": sha256_of_json_ids}`.
  - Also attach `config_id` if provided, and `directory_bf16` flag.

### 5. `meis_v5/train_week1c.py` (NEW)
- Unified runner for ALL 11 configs `A0..A10` and seeds `511, 512, 513`.
- Implement `build_paired_week1c_model(config_id: str, seed: int, tiny: bool, device: torch.device) -> tuple[nn.Module, dict[str, str]]`:
  - Seed Python/NumPy/Torch identically before construction.
  - Construct `backbone` weights identically across ALL 11 configs (`A0..A10`) by constructing `ref_c4 = build_model("c4_rtr", build_week1c_cfg("A8", tiny))` on CPU first, recording `post_init_rng = _rng_state(device)` right after `ref_c4` (WAIT: make sure `A8` and `A9` have exact same state_dict keys and shapes because `K` adds no params!).
  - Actually even cleaner for exact `W02` pairing:
    1. Seed `(seed)`. Build `ref_backbone = build_model("full_causal", ModelConfig.tiny() if tiny else ModelConfig())` on CPU; copy `backbone_sd = ref_backbone.state_dict()`.
    2. Build target `cfg = build_week1c_cfg(config_id, tiny)`.
    3. For `A0..A3`: re-seed `(seed)`, build `model = build_model(spec.arm, cfg)` on CPU, load `backbone_sd` into `model.backbone.load_state_dict(backbone_sd, strict=True)`.
    4. For `A4..A9`: re-seed `(seed)`, build `model = build_model(spec.arm, cfg)` on CPU, load `backbone_sd` into `model.backbone.load_state_dict(backbone_sd, strict=True)`. (Notice `A4` & `A5` share identical `backbone` AND identical reader weights except `A5`'s `diff_lambda`; `A8` & `A9` are 100% bitwise identical!)
    5. For `A10`: re-seed `(seed)`, build `ref_a8 = build_model("c4_rtr", build_week1c_cfg("A8", tiny))` on CPU, load `backbone_sd` into `ref_a8.backbone`, capture `post_init_rng = _rng_state(device)`, build `model = build_model("c4_rtr", cfg)` on CPU, copy `ref_a8.state_dict()` slicing `reader.page_key.weight` and `reader.q_bucket.weight` to `[:cfg.page_directory_dim]`, load into `model`, and restore `post_init_rng`!
    6. Compute SHA-256 hex digests: `backbone_sha256` (over sorted backbone param names+bytes), `full_sha256` (over sorted all param names+bytes), `rng_sha256` (canonical hash of serialized CPU torch RNG state). Return `model.to(device), {"backbone_sha256": ..., "full_sha256": ..., "rng_sha256": ...}`.
  - Double-check: `A8` & `A9` will have identical `backbone_sha256`, `full_sha256`, AND `rng_sha256`; `A10` will have identical `backbone_sha256` AND identical `rng_sha256` AND exact first-64-row match on `page_key`/`q_bucket` with `A8/A9`; ALL `A0..A10` will have identical `backbone_sha256`!
- CLI flags:
  - `--config-id` (choices `A0..A10`, required)
  - `--seed` (int, default `511`)
  - `--data-dir` (Path, optional for `--tiny`)
  - `--out-dir` (Path, default `results_week1c`)
  - `--ckpt-dir` (Path, default `ckpts_week1c`)
  - `--resume-from` (Path, optional)
  - `--updates` (int, default `512`)
  - `--lr-total-updates` (int, default `512`)
  - `--microbatch-size` (int, default `8`)
  - `--eval-families` (int, default `512`)
  - `--text-batches` (int, default `16`)
  - `--gpu-sec-cap` (float, default `7200.0`)
  - `--tiny` (action="store_true")
  - `--keep-opt-ckpt` (action="store_true")
  - `--eval-timing-fixture` (action="store_true"): runs non-confirmation timing fixture at the final update (`split="train", seed=202799`, `text_val_offsets={"fineweb_val": 0, "wikitext103_val": 0}`, `long_probe_offsets={16384: 262144, 32768: 327680}`, `skip_f1_depth3_4=True`, `strict_na_unsupported=True`, `run_long_probes=not tiny`, `forbid_text_wrap=True`). Saves `<slot_id>_timing_fixture.json`.
  - `--confirm-eval` (action="store_true"): opens locked confirmation split (`split="eval", seed=202705`, `n_families=512`, `n_text_batches=16`, `text_val_offsets=WEEK1C_CONFIRM_TEXT_OFFSETS`, `long_probe_offsets=WEEK1C_LONG_PROBE_OFFSETS`, `forbid_text_wrap=True`, `strict_na_unsupported=True`, `run_long_probes=not tiny`). **Guard**: raise `ValueError` if `--confirm-eval` is used with `--updates != --lr-total-updates` (unless `--tiny`) OR combined with `--eval-timing-fixture`!
- Training update loop:
  - Reuse `PILOT`, `build_update_samples`, and `_synthetic_losses` logic, **BUT** write a local `_update_week1c` (do NOT modify `train_week1b.py`!) that passes `native_c1_f2=(config_id in ("A4", "A5"))` into `model.forward_train_batch(...)` and records:
    - `c1_f2_payload_counts_mean`, `c1_f2_used_log_prior_count` (when `A4/A5`)
    - `diff_lambda` (when `A5`)
    - `reader_metrics` via safe `_safe_reader_metrics(model.reader)` (handles `A4..A7` which have `lambda_scope`, `lambda_entity`, `eq_bias_abs_mean` without `page_key`, AND `A8..A10` which also have `dir_grad_norm` and `bucket_tau`!).
  - Save `<slot_id>.opt.pt` **BEFORE** any eval/timing fixture so `u=96` canaries preserve pre-eval RNG for exact continuation to `u=512`!
  - Save `<slot_id>_final_model.pt` and `<slot_id>_result.json` cleanly with `config_id`, `slot_id`, `arm`, `seed`, `init_hashes`, `is_diagnostic_canary`, `eval_wall_sec`, `t_75`, `allocated_wall_sec`, `train_meta`, `systems`.

### 6. `tests/v5/test_week1c_core.py` (NEW)
Thorough unit tests (fast on CPU with `tiny=True`, plus optional CUDA guard if available):
- `W01`: `len(WEEK1C_CONFIGS) == 11`, `len(WEEK1C_SLOTS_33) == 33`, all 33 `slot_id` unique.
- `W02`: `backbone_sha256` identical across all `A0..A10`; `A8 == A9` full+RNG hashes; `A10` exact first-`d_dir`-row slice of `A8`/`A9` + identical `backbone_sha256` + identical `rng_sha256`; `A4` & `A5` identical `backbone_sha256` & shared reader weights.
- `W03`: `A4..A10` all have `header_encoder_mode=="rel_attn"`, `role_specific_matching==True`, `gate_genuine_bindings==True`.
- `W04`: `A4` and `A5` F2 training with `native_c1_f2=True` produce `train_payload_count == 1 (M1), 2 (M2), 16 (M3-M5)`, `train_used_log_prior == True`, **non-zero gradients into `reader.q1`/`reader.addr` purely from `answer_loss`**, and **non-zero `diff_lambda.grad` on `A5`**.
- `W05`: `evaluate_model(..., strict_na_unsupported=True)` marks `f2_interference_controlled` as `status="N/A"` on `A0..A5` (never copying natural F2) and marks unsupported ablations as `status="N/A"`.
- `W06`: `family_manifest` present with exact counts & SHA-256; `f1_depth3_4` strictly separated from `f1_std`/`f1_reord`; `skip_f1_depth3_4=True` works.
- `W07`: `get_val_text_batches(..., start_offset=..., forbid_wrap=True)` raises `ValueError` on wrap, produces disjoint hashes vs offset `0`, and records `text_span_manifest`.
- `W08`: `directory_bf16=True` produces actual BF16 summary/key storage driving page opening without crashing on CPU & CUDA, and matches FP32 on clear cases.
- Smoke test `train_week1c` tiny: `A0`, `A4`, `A5`, `A8`, `A9`, `A10` run `2` updates + `--eval-timing-fixture`, and `A10` canary `1` -> resume `2` matches continuous `2`-update weights/loss closely and guards against `--confirm-eval` on partial canary!

## Verification Before Finishing
1. Run `python3 -m pytest -W error -p no:anyio tests/v5/test_week1c_core.py` (CPU) and report exact count.
2. Verify `git diff --stat -- remapkv/ hegelkv/ meis_v5/benchmarks/ meis_v5/train_regime_s.py meis_v5/train_week1b*.py meis_v5/aggregate_regime_s.py` is empty.
3. Verify ONLY the 6 whitelisted files were created/modified.
4. Write a concise summary to `workflow/04_meis_v5_arch/week1c/reports/codex_w1c_wave1_core.md`.
