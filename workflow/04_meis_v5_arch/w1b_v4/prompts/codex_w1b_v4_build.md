# Surgical Harness — MEIS v5 Week-1b-v4 (`c4_rtr` K=4 Balanced Sub-Page Prototypes)

You are implementing **Week-1b-v4** in `/home/erzhu419/mine_code/MEIS/.meis_v5_wt` (branch `meis-v5-hegel-attention`) strictly per the Turn-5 ruling (`workflow/04_meis_v5_arch/w1b_v3/03_web_turn5_reply.md`) and triage contract (`workflow/04_meis_v5_arch/w1b_v4/00_triage_decision.md`).
Respond in **English**.

## Strict File Whitelist (EDIT/CREATE ONLY THESE 6 FILES)
1. `meis_v5/config.py`
2. `meis_v5/arms.py`
3. `meis_v5/eval_regime_s.py`
4. `meis_v5/train_week1b_v4.py` (NEW)
5. `tests/v5/test_week1b_v3.py` (ONLY add `"page_directory_num_prototypes"` to `omitted` in `test_legacy_checkpoint_configs_and_modules` — zero other changes!)
6. `tests/v5/test_week1b_v4.py` (NEW)

## Hard Anti-Drift Bans
- ZERO diff on `_binding_vectors` in `meis_v5/arms.py`, `meis_v5/benchmarks/*`, `meis_v5/train_regime_s.py`, `meis_v5/train_week1b.py`, `meis_v5/train_week1b_v2.py`, `meis_v5/train_week1b_v3.py`, and frozen MEIS v1–v4 / `workflow/` archives.
- Keep ALL existing 113 tests in `tests/v5/` passing without breaking legacy v1/v2/v3 checkpoint configs, `state_dict` schemas, or monkeypatch signatures (`_build_page_summaries(pages, records, embedding)` 3-arg call when `K == 1`, `_partition_live_terminals` 7-arg call).
- Keep all directory projections, prototype normalizations, and log-mean-exp reductions strictly in **FP32** (`torch.autocast(..., enabled=False)`).
- NEVER materialize a `[P, 2*B, d]` tensor (e.g. `6435 x 16 x 128`) during exhaustive supervision. Gather scalar dot products `z[I]` only.
- NEVER register `_BALANCED_PROTO_INDEX` or `_BALANCED_SIGNS` as module buffers or `state_dict` entries.
- NEVER leak `payload_token_ids`, `valid_*`, `is_valid_gt`, query, or `physical_pos` into page assignments or prototype grouping.

## Exact Required Changes

### 1. `meis_v5/config.py`
- Add `page_directory_num_prototypes: int = 1` to `ModelConfig`.
- In `__post_init__`:
  - Raise `ValueError` if `self.page_directory_num_prototypes < 1`.
  - If `self.page_directory_num_prototypes > 1`: require `self.page_directory_mode == "norm_additive"` and `self.terminal_header_budget % self.page_directory_num_prototypes == 0`.
- In `to_dict()`: add `v4_fields = ("page_directory_num_prototypes",)` to the default-omitted tuple loop `(v2_fields, v3_fields, v4_fields)` so v1/v2/v3 checkpoints keep identical saved dicts.

### 2. `meis_v5/arms.py`
- Add `import hashlib` at top.
- **Stable record-ID priority helpers** (independent of payload, header tokens, destination key, query, labels, and `physical_pos`):
  ```python
  def _page_sort_key(family_id: str, record: StructuredRecord) -> tuple[bytes, str]:
      digest = hashlib.blake2b(f"meis_v5_page:{family_id}:{record.record_id}".encode("utf-8"), digest_size=8).digest()
      return (digest, record.record_id)

  def _proto_sort_key(family_id: str, record: StructuredRecord) -> tuple[bytes, str]:
      digest = hashlib.blake2b(f"meis_v5_proto:{family_id}:{record.record_id}".encode("utf-8"), digest_size=8).digest()
      return (digest, record.record_id)
  ```
- **Non-persistent indexed balanced prototype cache**:
  - `_BALANCED_PROTO_INDEX: dict[tuple[int, int, str], Tensor] = {}`
  - `_balanced_partition_indices(page_size: int, num_prototypes: int, device: torch.device) -> Tensor`:
    - Validate `num_prototypes >= 1` and `page_size % num_prototypes == 0`. Let `g = page_size // num_prototypes`.
    - Build under `with torch.inference_mode(False):` in **exact row-for-row alignment** with `_balanced_sign_matrix(page_size, device)`: for each `rest in combinations(range(1, 2 * page_size), page_size - 1)`, `pos = (0, *rest)` (ascending), `neg = tuple(j for j in range(2 * page_size) if j not in pos_set)` (ascending). Reshape each page into `num_prototypes` consecutive slices of length `g` -> tensor shape `[P, 2, K, G]`, `dtype=torch.long` (`[6435, 2, 4, 2]` for `B=8, K=4`; `[35, 2, 2, 2]` for `B=4, K=2`; `[35, 2, 4, 1]` for `B=4, K=4`).
- **Separate `page_layout` from `ablation` cleanly (100% backward compatible)**:
  - Helper `_normalize_layout_and_ablation(ablation: str | None, page_layout: str | None) -> tuple[str | None, str | None]`:
    - Valid `page_layout`: `(None, "sorted", "random_balanced", "rank_stratified")` (else `ValueError`).
    - Map legacy ablation aliases:
      - `"random_balanced_pages"` -> `(None, "random_balanced")`
      - `"rank_stratified_pages"` -> `(None, "rank_stratified")`
      - `"force_gold_page_only_random"` -> `("force_gold_page_only", "random_balanced")`
    - If both an alias ablation and an explicit `page_layout` are passed and they disagree, raise `ValueError`.
  - Thread `page_layout: str | None = None` through `_RegimeS.forward_sample`, `_MemoryReader.structured`, `_MemoryReader._resolve`, and `_MemoryReader._partition_live_terminals` (default `None` so all existing positional callers continue working untouched).
  - In `_partition_live_terminals(self, live_phys, t_limit, sample, ablation, training, eval_only, records, page_layout=None)`:
    - Call `ablation, layout = _normalize_layout_and_ablation(ablation, page_layout)`.
    - If `training and not eval_only and self.cfg.page_directory_train_layout == "random_balanced" and layout is None`: preserve exact `torch.randperm(len(live))` path (so `test_training_pages_ignore_target_and_payload` passes unchanged).
    - Else if `layout == "random_balanced"`: sort `live` by `_page_sort_key(sample.family_id, records[i])` and slice into pages of `t_limit`.
    - Else if `layout == "rank_stratified"`: sort `live` by `(records[i].header_token_ids[-1], records[i].record_id)` first, then keep the exact `low`/`high` `random.Random(f"rank_strat:{sample.family_id}")` half-split (now `reord`-invariant in F1 while preserving M7 `layouts[0] == layouts[1]`).
    - Else (`None` or `"sorted"`): sort `live` by `(records[i].header_token_ids[-1], records[i].record_id)` and slice into pages of `t_limit`.
  - In `_resolve`: normalize `ablation, layout = _normalize_layout_and_ablation(ablation, page_layout)` near the top (passing `ablation` and `page_layout=layout` downstream to `_partition_live_terminals`). Ensure `ablation="no_binding"` works identically on `page_layout="random_balanced"`, `"rank_stratified"`, or `"sorted"`, and `ablation="force_gold_page_only"` works cleanly on any `page_layout`.
- **Multi-prototype `_PageSummaries`, `_build_page_summaries`, and `_score_pages`**:
  - Define `class _PageSummaries(NamedTuple): vectors: Tensor; valid_mask: Tensor`.
  - `_build_page_summaries(self, pages, records, embedding: nn.Embedding, *, family_id: str = "")`:
    - When `self.cfg.page_directory_num_prototypes == 1`: keep exact existing `[P, d]` FP32 tensor return!
    - When `k = self.cfg.page_directory_num_prototypes > 1`: in FP32 (`torch.autocast(device.type, enabled=False)`), compute `vectors` `[P, K, d]` (FP32, initialized to zeros) and `valid_mask` `[P, K]` (`bool`, initialized to False). For each page `p`, sort its record indices by `_proto_sort_key(family_id, records[i])`. Split `m = len(ordered)` into `K` balanced contiguous slices using `q, r = divmod(m, k)` (group `j` gets size `q + (1 if j < r else 0)`). For each non-empty slice `group`, compute normalized key vectors `F.normalize(self.page_key(embedding(ids)).float(), dim=-1)`, sum them, divide by `sqrt(len(group))`, store in `vectors[p, j]`, and set `valid_mask[p, j] = True`. Return `_PageSummaries(vectors, valid_mask)`.
    - **CRITICAL monkeypatch compatibility in `_resolve`**: call `self._build_page_summaries(pages, records, embedding, family_id=sample.family_id)` ONLY when `self.cfg.page_directory_num_prototypes > 1`, else call `self._build_page_summaries(pages, records, embedding)` with 3 positional args.
  - `_score_pages(self, summaries, query_vec: Tensor) -> Tensor`:
    - Legacy and `K == 1` (`isinstance(summaries, Tensor)` and `summaries.ndim == 2`): keep existing path untouched.
    - Multi-prototype (`isinstance(summaries, _PageSummaries)`): in FP32 (`torch.autocast(summaries.vectors.device.type, enabled=False)`), `u = F.normalize(self.q_bucket(query_vec.float()).float(), dim=-1)`, `proto_scores = self._page_tau() * (summaries.vectors @ u)` (`[P, K]`), mask `~summaries.valid_mask` to `-torch.inf`. For rows with at least one valid prototype, return `torch.logsumexp(safe_scores, dim=-1) - summaries.valid_mask.sum(dim=-1).float().clamp_min(1.0).log()`. For any all-false row, return `-torch.inf`.
- **Exact indexed `_exhaustive_margins(self, live_phys, t_pos, records, embedding, address, t_limit, *, family_id: str = "") -> Tensor`**:
  - When `self.cfg.page_directory_num_prototypes == 1`: keep exact existing `S @ z` implementation.
  - When `k = self.cfg.page_directory_num_prototypes > 1`:
    - Require `t_limit % k == 0` and `len(live_phys) == 2 * t_limit`.
    - Canonicalize `live_canon = sorted(live_phys, key=lambda i: _proto_sort_key(family_id, records[i]))`.
    - Map `gold_rec = live_phys[t_pos]` to `t_canon = live_canon.index(gold_rec)`.
    - Inside `with torch.autocast(device.type, enabled=False):`:
      - `key_ids = torch.tensor([records[i].header_token_ids[-1] for i in live_canon], device=device)`
      - `E = F.normalize(self.page_key(embedding(key_ids)).float(), dim=-1)`
      - `u = F.normalize(self.q_bucket(address.float()).float(), dim=-1)`
      - `z = E @ u` (shape `[2*t_limit]`)
      - `S = _balanced_sign_matrix(t_limit, device)`
      - `I = _balanced_partition_indices(t_limit, k, device)` (shape `[P, 2, K, G]`)
      - `g = t_limit // k`
      - `pair_scores = (self._page_tau() / sqrt(g)) * z[I].sum(dim=-1)` (shape `[P, 2, K]`)
      - `page_logits = torch.logsumexp(pair_scores, dim=-1) - log(k)` (shape `[P, 2]`)
      - return `S[:, t_canon] * (page_logits[:, 0] - page_logits[:, 1])`
  - In `_resolve`: pass `family_id=sample.family_id` to `_exhaustive_margins` (kwarg) when `K > 1` (safe to pass always since `*, family_id: str = ""` is accepted by both paths). Keep natural `conditional.detach()` for `extras["exhaustive_dir_acc"]` and `extras["exhaustive_dir_mean_margin"]`, separate from gold-binding `address` for `stages["bucket"]`.
- **3-tuple variant support in `forward_eval_batch`**:
  - Accept either `(ablation, payload_budget)` or `(ablation, payload_budget, page_layout)` in `variants` (unpacking `page_layout = variant[2] if len(variant) == 3 else None`).
  - Pass `page_layout=page_layout` to `self.reader._resolve(...)`.
  - Keep `seen` deduplication safe when `page_layout` varies (dedup key stays `selected` + `prior is None`, which is fine because value-reading depends only on `selected` and `prior`, not on page layout!).

### 3. `meis_v5/eval_regime_s.py`
- Update `_eval_variants_batch` type annotation and unpacking to accept either 2-tuples `(ablation, payload_budget)` or 3-tuples `(ablation, payload_budget, page_layout)` in both batched and `force_sequential` paths (passing `page_layout` to `model.forward_sample` when not `None`). Keep `evaluate_model` behavior identical otherwise.

### 4. `meis_v5/train_week1b_v4.py` (NEW)
- Mirror `meis_v5/train_week1b_v3.py` cleanly, scoped strictly to single arm `ARMS = ("c4_rtr",)`.
- `build_v4_cfg(tiny: bool) -> ModelConfig`: `replace(build_v3_cfg(tiny), page_directory_num_prototypes=4)`.
- Defaults: `--arm c4_rtr` (default `"c4_rtr"`, choices `ARMS`), `--seed 501`, `--out-dir results_w1b_v4`, `--ckpt-dir ckpts_w1b_v4`, `--updates 512`, `--lr-total-updates 512`, `--eval-every 64,512`, `--dev-families 128`, `--dev-seed 202702`, `--microbatch-size 8`, `--gpu-sec-cap 1800.0`.
- Reuse `PILOT`, `_pilot_gates`, `_update`, `build_update_samples` from `.train_week1b` and `_reader_metrics` from `.train_week1b_v3` (plus `_atomic_save`, `_restore_rng`, `_rng_state`, `_sample_gpu`, `learning_rate` from `.train_regime_s`).
- Preserve interrupted-eval safe checkpointing, atomic saves, `SCHEDULEURM_PROGRESS:` logging, and `--keep-opt-ckpt`.

### 5. `tests/v5/test_week1b_v3.py`
- In `test_legacy_checkpoint_configs_and_modules` ONLY, add `"page_directory_num_prototypes"` to the `v3` omitted set (or define `v4 = {"page_directory_num_prototypes"}` and omit `v2 | v3 | v4` and `v3 | v4` for tiny/v2). Touch ZERO other lines in `test_week1b_v3.py`.

### 6. `tests/v5/test_week1b_v4.py` (NEW)
Include deterministic CPU tests covering:
1. `ModelConfig` v4 validation (`K=0` raises, `K>1` with `legacy` raises, `K>1` with non-dividing `t_limit` raises) and backward compatibility of v1/v2/v3 `to_dict()` / `state_dict()`.
2. Exact FP32 equivalence (`atol=1e-5`, including under `bf16` autocast) between indexed `I` (`_exhaustive_margins`) and explicit `_build_page_summaries` + `_score_pages` for ALL three `(b=8, K=4)` (`[6435, 2, 4, 2]`), `(b=4, K=2)` (`[35, 2, 2, 2]`), and `(b=4, K=4)` (`[35, 2, 4, 1]`), verifying `I` is NOT in `state_dict()` and `I` is cached on repeated calls.
3. Analytical vs finite-difference gradient check wrt `z` and `page_log_tau` (in FP64/FP32) AND non-zero finite gradients on `page_key.weight`, `q_bucket.weight`, and `page_log_tau`.
4. Ideal orthogonal `K=4, tau=16` margin equals `log((exp(16 / sqrt(2)) + 3) / 4)` (`9.927...`, `atol=1e-4`), plus partial-page normalization & empty-prototype `-inf` masking (page sizes `[8, 3]` and `[8, 5]` with `K=4`, poisoned `PAD_ID` ignored).
5. Stable `record_id` membership parity across F1 `std`/`reord` pairs on BOTH `page_layout="random_balanced"` and `page_layout="rank_stratified"` (matching both page `record_id` sets AND within-page `K=4` prototype `record_id` pairs!), plus physical-matched M7 twin parity (`raw_pages[0] == raw_pages[1]` and identical `K=4` prototype pairs).
6. Separated `page_layout` + `ablation` API: `page_layout="random_balanced"` with `ablation=None`, `ablation="no_binding"`, and `ablation="force_gold_page_only"` share exact page assignments; legacy aliases produce identical results; conflicting `ablation` + `page_layout` raises `ValueError`.
7. Zero payload/label leak: `G0 == 0.0` (`_payload_probe` PASS), mutating payloads or `valid_*`/`is_valid_gt` leaves `bucket_logits`, prototype groupings, and selected indices unchanged; natural `exhaustive_dir_acc` is separated from gold-binding loss.
8. `forward_sample` / `forward_train_batch` / `forward_eval_batch` (with 3-tuple variants `(ablation, payload_budget, page_layout)`) exact parity, plus `_eval_variants_batch` parity with `force_sequential=True`.
9. Tiny CPU resume smoke test for `train_week1b_v4.py` (`updates=1` -> `--resume-from` -> `updates=2`, verifying `SCHEDULEURM_PROGRESS:`, `gpu_sec_cap=1800`, and `ModelConfig(**final["cfg"]).page_directory_num_prototypes == 4`).

## Verification & Report
- Run syntax check (`python3 -m py_compile` on all 6 files) and run `pytest -W error -p no:anyio tests/v5/test_week1b_v4.py` locally ONLY if fast? Actually remember the global rule: route full `pytest` suites to `scheduleurm` on `jtl311linux`! So do `python3 -m py_compile` on all 6 files only (do NOT run the full `pytest` suite locally); report clearly that `pytest` will be dispatched to `jtl311linux` via `scheduleurm`.
- Confirm `git diff --stat` touches ONLY the 6 whitelisted files and has zero diff on frozen paths.
- Summarize every edit concisely in your final message.
