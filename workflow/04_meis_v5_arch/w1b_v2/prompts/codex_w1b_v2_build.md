# Neon Surgical Harness Prompt — MEIS v5 Week-1b-v2 Micro-Repair

You are implementing the **Week-1b-v2 micro-repair** approved in Turn 3 (`workflow/04_meis_v5_arch/w1b_pilot/03_web_turn3_reply.md` and `workflow/04_meis_v5_arch/w1b_v2/00_triage_decision.md`). Respond concisely in **English** with a summary of exact files edited, key math/invariants verified, and any caveats.

## Hard File Whitelist & Anti-Drift Rules

- **Allowed files to edit/create ONLY**:
  1. `meis_v5/config.py`
  2. `meis_v5/arms.py`
  3. `meis_v5/eval_regime_s.py`
  4. `meis_v5/train_week1b_v2.py` (NEW)
  5. `tests/v5/test_week1b_v2.py` (NEW)
- **STRICTLY FORBIDDEN (ZERO diff)**:
  - `remapkv/`, `hegelkv/`, `paper*/`, `phase*/`, `workflow/`
  - `meis_v5/train_week1b.py`, `meis_v5/train_regime_s.py`, `meis_v5/backbone.py`, `meis_v5/contracts.py`, `meis_v5/benchmarks/*`, `tests/v5/test_week1b_pilot.py`, and all other existing tests.
  - **FREEZE `_binding_vectors` in `meis_v5/arms.py`** (zero change to lines 283–296).
  - **NO mixed-`k` training**, NO extra cross-attention layers, NO changes to Week-1b data mixture, loss weights (`0.25/0.0/0.45/0.20/0.10/0.0`), base-240 codes, `teacher_route=True` (`k=1`), or original learned-`NULL` policy.
- Do NOT run remote GPU jobs or heavy pytest sweeps inside Codex (we run `pytest` via `scheduleurm` on `jtl311linux` after your build). You may run a quick `python3 -m py_compile` check on edited files if helpful.

## Exact Specification

### 1. `meis_v5/config.py`
Add 6 backward-compatible opt-in fields to `ModelConfig` (preserving exact legacy Week-1a/1b defaults so all 87 existing tests and old checkpoints remain 100% unchanged):
```python
page_directory_mode: str = "legacy"  # "legacy" | "norm_additive"
header_encoder_mode: str = "conv"    # "conv" | "attn"
gate_genuine_bindings: bool = False
page_directory_tau_init: float = 16.0
page_directory_tau_min: float = 1.0
page_directory_tau_max: float = 64.0
```
Validate in `__post_init__`:
- `page_directory_mode in ("legacy", "norm_additive")`
- `header_encoder_mode in ("conv", "attn")`
- `0 < page_directory_tau_min <= page_directory_tau_init <= page_directory_tau_max`

### 2. `meis_v5/arms.py`
Implement three strictly scoped opt-in changes (zero behavior change under default legacy flags):

**(a) Normalized Additive Kernel Page Directory (`cfg.page_directory_mode == "norm_additive"`)**
- In `_MemoryReader.__init__`: when `arm == "c4_rtr"` and `cfg.page_directory_mode == "norm_additive"`, add:
  - `self.page_key = nn.Linear(cfg.d_model, d, bias=False)`
  - `self.q_bucket = nn.Linear(cfg.d_model, d, bias=False)`
  - `self.page_log_tau = nn.Parameter(torch.tensor(math.log(cfg.page_directory_tau_init), dtype=torch.float32))`
- Add shared differentiable helpers:
  - `_build_page_summaries(self, pages, records, embedding) -> Tensor` (`[num_pages, d]`, float32):
    - Uses ONLY public `records[i].header_token_ids[-1]` (zero payloads, zero validity labels).
    - Pads variable-size pages (e.g., trailing partial page) with `PAD_ID` and a boolean `page_mask`.
    - Computes `key = F.normalize(self.page_key(embedding(token_ids)).float(), dim=-1)` (use `eps=1e-6` or PyTorch default `1e-12` — default `F.normalize` is fine).
    - Computes `summary = (key * page_mask.unsqueeze(-1)).sum(dim=1) / page_sizes.float().clamp_min(1.0).sqrt().unsqueeze(-1)`.
    - Note: do NOT divide by `sqrt(d)` afterwards!
  - `_score_pages(self, summaries, query_vec) -> Tensor` (`[num_pages]`, float32):
    - `u = F.normalize(self.q_bucket(query_vec).float(), dim=-1)`
    - `tau = self.page_log_tau.float().exp().clamp(self.cfg.page_directory_tau_min, self.cfg.page_directory_tau_max)`
    - Returns `tau * (summaries @ u)` (no extra `1/sqrt(d)` factor).
- In `_resolve` when `adaptive` and `len(terminals) > t_limit`:
  - Keep existing `live` / `pages` partitioning (no change to budget `t_limit = 8`).
  - When `cfg.page_directory_mode == "norm_additive"`:
    - Build `page_summaries = self._build_page_summaries(pages, records, embedding)` ONCE.
    - Compute `bucket_logits = self._score_pages(page_summaries, conditional)`.
    - Record diagnostics in `extras`: `bucket_logits` (`bucket_logits.detach()`), `bucket_margin` (`float((top2[0] - top2[1]).item())`), `bucket_tie` (`bool(top2[0] - top2[1] <= 1e-6)`), `bucket_tau` (`float(self.page_log_tau.float().exp().clamp(...).item())`), `bucket_probs` (`bucket_logits.softmax(-1)`), `bucket_index` (`chosen`).
  - **Training-time `stages["bucket"]` recomputation**: reuse the exact same `page_summaries` and `self._score_pages(page_summaries, address)` so gradients (`p_j - 1[j=j*]`) flow through `page_key`, `q_bucket`, and `page_log_tau` identically for both page hit and page miss!
  - **Diagnostic `ablation == "force_gold_page_only"`** (when `adaptive` and `len(pages) > 1`):
    - Keep natural Pass-1 binding, ordinary 8-way terminal ranking, and `NULL` competition untouched!
    - Override `chosen` to the first page index `j` containing any record in `memory.valid_terminal_ids` (if `targets` is non-empty and such a page exists; else keep natural `chosen`). Also compute `bucket_logits` / `bucket_index` / `bucket_probs` cleanly first so diagnostics reflect the natural choice vs forced page (`extras["forced_gold_page"] = True`).
    - When `len(pages) <= 1`, `ablation == "force_gold_page_only"` behaves identically to `ablation=None`.

**(b) 1-Layer Shared Intra-Header Self-Attention (`cfg.header_encoder_mode == "attn"`)**
- In `_MemoryReader.__init__`:
  - If `cfg.header_encoder_mode == "attn"`, create:
    ```python
    self.hdr_attn = nn.TransformerEncoderLayer(
        d, nhead=4, dim_feedforward=2 * d, dropout=0.0, activation=F.silu,
        batch_first=True, norm_first=True, bias=False,
    )
    ```
    (Do not instantiate `self.hdr_local` in `"attn"` mode, keeping parameter sets crisp and clean.)
  - Retain `self.hdr_pos` and `self.hdr_norm` (`nn.LayerNorm(d)`).
- In `encode_addresses`:
  - Under `"attn"` mode: `x = self.addr(embedding(ids)) + self.hdr_pos(pos.clamp_max(self.hdr_pos.num_embeddings - 1))`, `pad_mask = pos >= lengths[:, None]` (`True` = ignored padding), `h = self.hdr_attn(x, src_key_padding_mask=pad_mask)`, masked mean-pool `(h * keep).sum(1) / lengths[:, None]`, then `self.hdr_norm(...)`.
  - Guarantee identical behavior across `c4_rtr` and `direct_ptr` (and zero leakage across headers or pad tokens).

**(c) Genuine-Binding Gate in Pass 1 (`cfg.gate_genuine_bindings == True`)**
- In `_resolve` when `two_pass`:
  - Define `genuine_bindings = tuple(i for i in bindings if records[i].role == "binding")` when `self.cfg.gate_genuine_bindings` else `bindings`.
  - Record `extras["genuine_binding_active"] = bool(genuine_bindings)` (when `two_pass`).
  - When `self.cfg.gate_genuine_bindings` and `not genuine_bindings` (e.g., F2 where all records have `role == "terminal"`, and F3 where all records have `role == "terminal"`):
    - Do **NOT** select a bogus Pass-1 binding (`binding_idx = None`, `out["selected_binding_idx"] = None`) and do **NOT** add `self.binding(...)` to `conditional` (`conditional = base`, `address = base`).
    - Still preserve `initial` header opening and `relate(opened)` so **F3 relational header inspection is 100% preserved**!
    - Also ensure the downstream check `if two_pass and bindings and binding_idx is None: ranked = ()` (around line 461!) checks **`genuine_bindings`** (NOT `bindings`) when `self.cfg.gate_genuine_bindings` is `True` — otherwise F2/F3 would wrongly wipe out `ranked = ()` and abstain on every single F2/F3 sample!! (CRITICAL catch — verify with unit test!)
  - When `self.cfg.gate_genuine_bindings` and `genuine_bindings` is non-empty (e.g., F1): run normal Pass-1 binding selection over `bindings` (or `genuine_bindings`, which are identical in F1!) and normal `self.binding(vectors[binding_idx])` addition.

Check parity across ALL three entry points: `forward_sample`, `forward_train_batch`, and `forward_eval_batch` (all route through `_resolve`, so verify no hidden assumption breaks in `_batch_queries` or `_read_batch`).

### 3. `meis_v5/eval_regime_s.py`
Extend `_revision` (additive keys ONLY — preserve all existing keys/values verbatim!) to record per-tier (`typed`, `learned`):
- `result[f"{tier}_case_step_acc"]`: dict mapping `f"{case}_s{step}"` -> accuracy float (`n` = `n_families`).
- `result[f"{tier}_case_errors"]`: dict mapping `case` -> total error count across all steps of that case.
- `result[f"{tier}_paired_aliasing_acc"]`: fraction of families where **both** `(aliasing, step=1)` AND `(aliasing, step=2)` are exact.
- `result[f"{tier}_aliasing_diagnostics"]`:
  - `s1_acc`, `s2_acc`, `s1_false_null_count`, `s1_false_null_rate`, `s2_null_count`, `s2_null_rate`, `s1_n`, `s2_n`.
  - Keep original learned-`NULL` policy strictly unchanged for primary scoring!
  - Note: `_eval_variants_batch` returns `(pred, gold, selected_indices, sens, lam)`. A false `NULL` on `aliasing s1` is `not selected_indices` (or `pred == [ABSTAIN_ID]` when `gold != [ABSTAIN_ID]`; report both `s1_selected_null_count` and `s1_abstain_pred_count`!).

### 4. `meis_v5/train_week1b_v2.py` (NEW)
Create a clean standalone trainer reusing `build_update_samples`, `_update`, `_synthetic_losses`, `_pilot_gates` from `meis_v5.train_week1b`:
- `build_v2_cfg(tiny: bool) -> ModelConfig`: builds `ModelConfig.tiny()` or `ModelConfig()` with `page_directory_mode="norm_additive"`, `header_encoder_mode="attn"`, `gate_genuine_bindings=True`, `page_directory_tau_init=16.0`, `page_directory_tau_min=1.0`, `page_directory_tau_max=64.0`.
- CLI flags: `--arm {full_causal, direct_ptr, c4_rtr}`, `--seed` (default `501`), `--data-dir`, `--out-dir`, `--ckpt-dir`, `--resume-from`, `--updates` (default `512`), `--lr-total-updates` (default `512`), `--eval-every` (default `64,512`), `--dev-families` (default `128`), `--dev-seed` (default `202702`), `--microbatch-size` (default `8`), `--gpu-sec-cap` (default `3600.0`), `--tiny`, `--keep-opt-ckpt`.
- Do NOT trigger the old single-arm `3 * arm_H_forecast > 3h` auto-stop at `u=96` (keep `budget_stop=False`; cumulative 3-arm repricing is enforced externally using the exact Turn-3 GPU-second formula across all 3 canaries!). Still track exact `allocated_wall_sec`, `t_75`, `last_eval_wall_sec`, `arm_gpu_s_forecast`, `H_spent = allocated_wall_sec / 3600`, `H_forecast = arm_gpu_s_forecast / 3600` (cleanly per-arm, noting `pilot_gate_scope`!).
- On `c4_rtr` updates, capture and log in each `updates_log` row (and print in `SCHEDULEURM_PROGRESS`):
  - `dir_grad_norm`: L2 norm of gradients across `(page_key, q_bucket, page_log_tau)` (before `optimizer.step()`, after `clip_grad_norm_` — or pre-clip, document clearly!).
  - `bucket_tau`: current `exp(page_log_tau).clamp(min, max)`.
- Save checkpoints and JSONs identically to `train_week1b.py` (`{run}.opt.pt` refreshed after every scheduled dev eval preserving pre-eval RNG; `{run}_final_model.pt`; `{run}_step_{step}.json`; `{run}_result.json`).
- Keep `pilot_gates` (`P1–P7`, checking `P1` at `args.updates`, and `P7` using `allocated_wall_sec <= args.gpu_sec_cap`, `G0`, `G1`, `peak_vram_mib < 10.8 * 1024`).

### 5. `tests/v5/test_week1b_v2.py` (NEW)
Add focused unit tests covering:
1. Legacy defaults produce zero structural change (`page_directory_mode=="legacy"`, `header_encoder_mode=="conv"`, `gate_genuine_bindings==False`).
2. Normalized additive kernel page directory:
   - Analytic orthogonal-key margin test (`tau=16, |P|=8` -> `logits_gold - logits_other == pytest.approx(16/math.sqrt(8), abs=1e-4)` and `p_gold ≈ 0.9965`).
   - Variable-size trailing page masking (`8` vs `3`).
   - Non-zero gradients into `page_key`, `q_bucket`, and `page_log_tau` on BOTH page hit and page miss.
   - Zero payload / validity-label leakage (`G0` diff `== 0.0`).
   - `forward_sample` vs `forward_train_batch` vs `forward_eval_batch` exact consistency.
3. 1-layer intra-header self-attention:
   - Separates two synthetic aliasing headers differing only in equality of tokens at positions `7` and `10` (`distance = 3`), with non-zero gradients.
   - Padding invariance (`max_abs_diff < 1e-5` in FP32).
4. Genuine-binding gate:
   - On `F2` (`role=="terminal"`): `selected_binding_idx is None`, `extras["genuine_binding_active"] is False`, `ranked` is NOT wiped to empty!
   - On `F3` (`role=="terminal"`): `extras["genuine_binding_active"] is False`, `inspected_headers_total == len(records)`, `valid_logits.numel() == len(records)`, non-empty `ranked` on supported worlds!
   - On `F1` (`role=="binding"`): `extras["genuine_binding_active"] is True` and normal Pass-1 binding runs.
5. `force_gold_page_only` ablation selects the gold page while preserving natural Pass-1 binding, 8-way ranking, and `NULL` competition.
6. `_revision` additive F3 per-case/per-step, paired aliasing, and false-`NULL` diagnostics.
7. `train_week1b_v2.py` tiny CPU end-to-end smoke: 1 update + resume to 2 updates (`c4_rtr` logs `dir_grad_norm` and `bucket_tau`), `full_causal` with `--lr-total-updates 4`, and saved `cfg` roundtrip.
