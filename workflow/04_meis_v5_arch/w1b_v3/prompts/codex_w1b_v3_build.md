# Neon Surgical Harness Prompt — MEIS v5 Week-1b-v3 Two-Reader Micro-Repair

You are implementing the **Week-1b-v3 micro-repair** approved in Turn 4 (`workflow/04_meis_v5_arch/w1b_v2/03_web_turn4_reply.md` and `workflow/04_meis_v5_arch/w1b_v3/00_triage_decision.md`). Respond concisely in **English** with exact files modified/created, mathematical invariants verified, and any caveats.

## Hard File Whitelist & Anti-Drift Rules

- **Allowed files to edit/create ONLY**:
  1. `meis_v5/config.py`
  2. `meis_v5/arms.py`
  3. `meis_v5/eval_regime_s.py`
  4. `meis_v5/train_week1b_v3.py` (NEW)
  5. `tests/v5/test_week1b_v3.py` (NEW)
- **STRICTLY FORBIDDEN (ZERO diff)**:
  - `remapkv/`, `hegelkv/`, `paper*/`, `phase*/`, `workflow/`
  - `_binding_vectors` in `meis_v5/arms.py` (must stay **verbatim untouched**)
  - `meis_v5/benchmarks/*`, `meis_v5/train_week1b.py`, `meis_v5/train_week1b_v2.py`, `meis_v5/train_regime_s.py`, `meis_v5/backbone.py`, `meis_v5/contracts.py`, and ALL existing test files.
  - NO extra cross-attention layers, NO mixed-`k` training, NO changes to Week-1b data mixture, loss weights (`0.25/0.0/0.45/0.20/0.10/0.0`), `teacher_route=True` (`k=1`), or original learned-`NULL` policy.
  - Do NOT hardcode header positions `7` or `10` anywhere. Do NOT inspect latent graph truth, `is_valid_gt`, `eligible_mask`, `meta["case"]`, or payload tokens inside any forward routing/encoding module.
- Do NOT run remote GPU jobs or heavy pytest sweeps inside Codex (we run `pytest` on `jtl311linux` via `scheduleurm`). You may run `python3 -m py_compile` locally.

## Exact Technical Specification

### 1. `meis_v5/config.py`
Add 3 backward-compatible opt-in fields to `ModelConfig`:
```python
page_directory_train_layout: str = "sorted"   # "sorted" | "random_balanced"
page_directory_supervision: str = "single"    # "single" | "exhaustive_balanced"
role_specific_matching: bool = False
```
- Extend `header_encoder_mode` validation to `("conv", "attn", "rel_attn")`.
- Validate `page_directory_train_layout in ("sorted", "random_balanced")` and `page_directory_supervision in ("single", "exhaustive_balanced")`.
- Extend `to_dict()` omission check to include these 3 new defaults (so legacy v1/v2 `to_dict()` outputs stay 100% identical for resume checks!).

### 2. `meis_v5/arms.py`
Preserve exact behavior for all prior configs (`legacy`, `conv`, `attn`, `sorted`, `single`, `role_specific_matching=False`). Add three strictly opt-in mechanisms:

**(a) Exhaustive Balanced-Partition Supervision + Random Balanced Training Layout (`c4_rtr`)**
- Module-level cached deterministic sign matrix builder `_balanced_sign_matrix(page_size: int, device: torch.device) -> Tensor`:
  - Returns FP32 tensor `S` of shape `[(1/2) * comb(2*page_size, page_size), 2*page_size]` with entries in `{-1.0, +1.0}`, `S[:, 0] == +1.0`, every row summing to `0.0` (exact balanced partitions, complementary duplicates eliminated).
  - For `page_size=8`: shape `(6435, 16)` (`0.393 MiB`). For tiny `page_size=4`: shape `(35, 8)`.
  - Cache by `(page_size, str(device))` in a module dict (non-persistent; never saved into `state_dict`!).
- Helper `_partition_live_terminals(live_sorted, t_limit, sample, ablation, training, eval_only, records)`:
  - `live_sorted`: `sorted((i for i in terminals if terminal_allowed[i]), key=lambda i: records[i].header_token_ids[-1])`
  - Case 1 — Training (`training and not eval_only and self.cfg.page_directory_train_layout == "random_balanced"`): shuffle a copy of `live_sorted` using `torch.randperm(len(live_sorted)).tolist()` (strictly target- and payload-independent!).
  - Case 2 — Eval `ablation in ("random_balanced_pages", "force_gold_page_only_random")`: shuffle a copy using `random.Random(f"rand_bal:{sample.family_id}")` (M7 counterfactual twins share `sample.family_id`, guaranteeing matched physical page assignments!).
  - Case 3 — Eval `ablation == "rank_stratified_pages"` (when `len(live_sorted) == 2 * t_limit` and `t_limit % 2 == 0`): split `live_sorted` into `low = live_sorted[:t_limit]`, `high = live_sorted[t_limit:]`, shuffle each independently with `random.Random(f"rank_strat:{sample.family_id}")`, and build `half = t_limit // 2` per half so `pages = [tuple(low[:half] + high[:half]), tuple(low[half:] + high[half:])]`. (If `len(live_sorted) != 2 * t_limit`, fall back to alternating split after sorting.)
  - Case 4 — Default (`ablation in (None, "force_gold_page_only")` or sorted training): use `live_sorted` as before.
- Natural inference (`eval_only=True` or before supervision) still opens strictly **1 page** (`t_limit` records) using `_build_page_summaries` + `_score_pages`.
- Support `ablation in ("force_gold_page_only", "force_gold_page_only_random")`: keep natural directory diagnostics (`bucket_index`, `bucket_logits`, `bucket_probs`), natural Pass-1 binding, ordinary 8-way terminal ranking, and `NULL` competition, overriding only the opened page to the first page containing any `memory.valid_terminal_ids`.
- Exhaustive supervision (`not eval_only and self.cfg.page_directory_supervision == "exhaustive_balanced"` and `len(live_phys) == 2 * t_limit` and `len(gold_positions) == 1`):
  - Compute in pure FP32 (`with torch.autocast(embedding.weight.device.type, enabled=False):`):
    - `key_ids = torch.tensor([records[i].header_token_ids[-1] for i in live_phys], device=device)`
    - `E = F.normalize(self.page_key(embedding(key_ids)).float(), dim=-1)` (`[2B, d]`)
    - `u = F.normalize(self.q_bucket(address).float(), dim=-1)` (`[d]`)
    - `tau = self._page_tau()`
    - `S = _balanced_sign_matrix(t_limit, device)` (`[P, 2B]`)
    - `z = E @ u` (`[2B]`)
    - `delta = (tau / sqrt(t_limit)) * (S @ z)` (`[P]`)
    - `signed_margin = delta * S[:, t_pos]` (`[P]`)
    - `stages["bucket"] = F.softplus(-signed_margin).mean()`
  - Record diagnostic scalars in `extras`: `exhaustive_dir_acc = float((signed_margin.detach() > 0).float().mean().item())`, `exhaustive_dir_mean_margin = float(signed_margin.detach().mean().item())`.
  - If `len(live_phys) != 2 * t_limit` or `len(gold_positions) != 1`, fall back cleanly to existing single-partition `_score_pages` CE.

**(b) Generic Intra-Header Pairwise Equality Relation (`header_encoder_mode == "rel_attn"`, identical for `c4_rtr` and `direct_ptr`)**
- Public header role parser `_public_header_roles(header: tuple[int, ...]) -> tuple[int, ...]`:
  - Uses ONLY public header token IDs (zero case names, zero labels, zero hardcoded positions `7` or `10`):
  - If `len(header) >= 5 and header[4] in (9, 10, 12)` (`ROOT/PROOF/RESTORE`):
    - First 5 roles: `(1, 2, 3, 4, 5)` (`SCOPE, ENTITY, NODE, EPOCH, KIND`).
    - Scan `pos = 5`:
      - `header[pos] == 13` (`EDGE`) and `pos + 2 < len(header)`: emit `(6, 7, 8)` (`EDGE_TAG, PREMISE, GROUP`), `pos += 3`.
      - `header[pos] == 14` (`DELETE`) and `pos + 1 < len(header)`: emit `(9, 10)` (`DELETE_TAG, DELETED_NODE`), `pos += 2`.
      - `header[pos] == 11` (`REVOKE`): emit `(11,)` (`REVOKE_TAG`), `pos += 1`.
      - Else: emit `(0,)`, `pos += 1`.
  - Else: emit `(0,) * len(header)`.
- In `encode_addresses`:
  - Compute `ids` (`[N, L]`), `roles` (`[N, L]`), `keep` (`[N, L]`, True = valid non-pad token).
  - Build `R` (`[N, L, L]`, float32):
    `i != j` AND `keep_i` AND `keep_j` AND `(ids_i == ids_j)` AND `(roles_i == roles_j)`.
  - Notice: in F3 `C = [scope, C, C, ...]`, `role[1]=2 (ENTITY)` and `role[2]=3 (NODE)` so `R[1, 2] == 0`! In F3 `aliasing`, both `GROUP` tokens carry `role=8` so `R[p1, p2] == 1` iff `g1 == g2`, regardless of header length or premise order (works identically on 17-token 4-premise headers!).
- Implement `_RelationalHeaderLayer(nn.Module)` (Pre-LN, `d=address_dim`, `nhead=4`, `d_ff=2*d`, `SiLU`, `dropout=0.0`, `bias=False`):
  - `self.norm1 = nn.LayerNorm(d)`, `self.qkv = nn.Linear(d, 3*d, bias=False)`, `self.out = nn.Linear(d, d, bias=False)`
  - `self.norm2 = nn.LayerNorm(d)`, `self.fc1 = nn.Linear(d, 2*d, bias=False)`, `self.fc2 = nn.Linear(2*d, d, bias=False)`
  - `self.eq_bias = nn.Parameter(torch.zeros(4))` (`[H]`)
  - `self.eq_val = nn.Parameter(torch.empty(4, d // 4))`; `nn.init.normal_(self.eq_val, std=0.02)`
  - `self.eq_resid = nn.Parameter(torch.empty(d))`; `nn.init.normal_(self.eq_resid, std=0.02)`
  - Forward `(x, R, keep)`:
    - `x = x + R.amax(dim=-1, keepdim=True).to(x.dtype) * self.eq_resid`
    - `h = self.norm1(x)` -> split `q, k, v` into `[N, H, L, d_h]`
    - Compute attention in FP32 for exact stability under BF16:
      `scores = (q.float() @ k.float().transpose(-1, -2)) / sqrt(d_h) + self.eq_bias.float()[None, :, None, None] * R[:, None]`
      Mask padded keys (`~keep[:, None, None, :]`) with `-torch.inf`; `attn = F.softmax(scores, dim=-1)` (also zero out padded query rows safely: `attn = attn.masked_fill(~keep[:, None, :, None], 0.0)` so no NaNs ever occur).
      Factored exact value sum:
      `y = (attn @ v.float()) + (attn * R[:, None]).sum(-1, keepdim=True) * self.eq_val.float()[None, :, None, :]`
    - `x = x + self.out(y.to(x.dtype).transpose(1, 2).flatten(-2))`
    - `x = x + self.fc2(F.silu(self.fc1(self.norm2(x))))`
    - Return `x` -> masked mean-pool `(x * keep[..., None]).sum(1) / lengths[:, None]` -> `self.hdr_norm(...)`.
  - Instantiate `self.hdr_rel_attn = _RelationalHeaderLayer(d, nhead=4, d_ff=2*d)` when `cfg.header_encoder_mode == "rel_attn"` (do NOT instantiate `hdr_local` or `hdr_attn`).

**(c) Role-Specific Query/Header Matching (`role_specific_matching == True`, identical for `c4_rtr` and `direct_ptr`)**
- In `_MemoryReader.__init__`: when `cfg.role_specific_matching`, add:
  - `self.field_scope = nn.Linear(cfg.d_model, d, bias=False)`
  - `self.field_entity = nn.Linear(cfg.d_model, d, bias=False)`
  - `self.lambda_scope = nn.Parameter(torch.tensor(4.0, dtype=torch.float32))`
  - `self.lambda_entity = nn.Parameter(torch.tensor(4.0, dtype=torch.float32))`
- Helper `_query_public_fields(sample: BatchSample) -> tuple[int, ...]`:
  - Read `start = sample.memory.query_start_idx`, `q_tokens = sample.input_ids[0, start:].tolist()`.
  - Slice up to `ANS_ID` if present. Strip leading `QUERY_SEP_ID` and optional leading `15` (`CONFIRM`). Return `tuple(q_tokens)`.
  - Zero CUDA sync risk if we pass CPU tokens or read once per `_resolve` (already matches existing `sample.input_ids[0, start:]` pattern in `arms.py:580`).
- Helper `_field_match_penalty(self, indices, records, q_fields, embedding) -> Tensor` (`[len(indices)]`, FP32, `>= 0.0`):
  - Only active when `self.cfg.role_specific_matching` and `len(q_fields) == 2` and `indices` is non-empty (else returns zeros).
  - Run under `with torch.autocast(device.type, enabled=False):`.
  - Clamp `lam_s = self.lambda_scope.float().clamp(0.0, 8.0)`, `lam_e = self.lambda_entity.float().clamp(0.0, 8.0)`.
  - For each record `i in indices`, `h = records[i].header_token_ids`:
    - If `len(h) >= 5 and h[4] in (9, 10, 12)`: apply BOTH `scope` (`q_fields[0]` vs `h[0]`) and `entity` (`q_fields[1]` vs `h[1]`).
    - Else if `len(h) == 3`: apply `scope` only (`q_fields[0]` vs `h[0]`). (No penalty on F1/F1-iso/capacity!)
  - Compute `1.0 - (F.normalize(W_r(emb(q_r)).float(), dim=-1) * F.normalize(W_r(emb(k_ir)).float(), dim=-1)).sum(-1)` multiplied by `lam_r`. Note exact `0.0` penalty when token IDs match (preserving score relative to `NULL`)!
  - In `fine_log_probs(indices, address, state, *, terminal=False)`: when `terminal and not competing and self.cfg.role_specific_matching and indices`, subtract `_field_match_penalty(...)` from `scores` **BEFORE** appending the `NULL` logit!
  - Strictly public tokens only — NEVER reads `query_scope_id`, `query_entity_id`, `eligible_mask`, `meta`, or `is_valid_gt`.

Check parity across `forward_sample`, `forward_train_batch`, and `forward_eval_batch` (also ensure `forward_eval_batch` passes `random_balanced_pages` / `rank_stratified_pages` / `force_gold_page_only_random` cleanly!).

### 3. `meis_v5/eval_regime_s.py`
Additive extensions to `_revision` ONLY (preserve all existing keys verbatim!):
- Add `result[f"{tier}_paired_conflicting_scopes_acc"]`: fraction of families where **both** `(conflicting_scopes, s1)` AND `(conflicting_scopes, s2)` are exact.
- Add `result[f"{tier}_other_17_events_errors"]`: sum of errors across all F3 cases excluding `aliasing` and `conflicting_scopes` (`V3-C <= 14`).
- Fix minor Tier-L P2: when `no_reader`, emit `s1_selected_null_count = None` (keeping `s1_false_null_count` and `s1_false_null_rate` using decoded abstention).

### 4. `meis_v5/train_week1b_v3.py` (NEW)
Create clean standalone trainer reusing `PILOT`, `_pilot_gates`, `_update`, `build_update_samples` from `meis_v5.train_week1b`:
- `ARMS = ("c4_rtr", "direct_ptr")` ONLY.
- `build_v3_cfg(tiny: bool) -> ModelConfig`: builds `ModelConfig.tiny()` or `ModelConfig()` with:
  `page_directory_mode="norm_additive"`, `page_directory_train_layout="random_balanced"`, `page_directory_supervision="exhaustive_balanced"`, `header_encoder_mode="rel_attn"`, `gate_genuine_bindings=True`, `role_specific_matching=True`, `page_directory_tau_init=16.0`, `page_directory_tau_min=1.0`, `page_directory_tau_max=64.0`.
- CLI defaults: `--out-dir results_w1b_v3`, `--ckpt-dir ckpts_w1b_v3`, `--updates 512`, `--lr-total-updates 512`, `--eval-every 64,512`, `--dev-families 128`, `--dev-seed 202702`, `--microbatch-size 8`, `--gpu-sec-cap 3600.0`.
- Copy `gates = dict(meta["last_dev_gates"])` before mutating `P1`/`P7`.
- Log in each `updates_log` row (and `SCHEDULEURM_PROGRESS`):
  - Both readers: `lambda_scope`, `lambda_entity`, `eq_bias_abs_mean`
  - `c4_rtr`: also `dir_grad_norm` (post-clip L2 norm over `page_key`, `q_bucket`, `page_log_tau`), `bucket_tau`.
- Track `allocated_wall_sec`, `t_75`, `last_eval_wall_sec`, `arm_gpu_s_forecast = spent + 1.10 * ((lr_total - step) * t_75 + panels * last_eval_wall_sec)`. Keep `budget_stop=False` (external cumulative watchdog enforces exact Turn-4 repricing).

### 5. `tests/v5/test_week1b_v3.py` (NEW)
Write crisp focused CPU unit tests covering:
1. Legacy `to_dict()` & v1/v2 checkpoint compatibility (all new fields omitted at defaults; invalid enum values raise `ValueError`).
2. **FP32 exact equivalence kill-switch**:
   - `_balanced_sign_matrix(4, cpu)` shape `(35, 8)` & `_balanced_sign_matrix(8, cpu)` shape `(6435, 16)`: verify `S[:, 0] == +1`, row sums `0`, all rows unique, values strictly `{-1, +1}`.
   - Verify exhaustive signed-margin vector `delta` matches explicit 2-page `_score_pages` logit difference `logits_page0 - logits_page1` to **`atol=1e-5`** in FP32 for BOTH tiny `(35, 8)` and full `(6435, 16)` (sampling 64 random partitions for full, plus verifying exact analytical `E[m]` and `SD(m)` over all 6,435 rows!).
   - Verify gradients flow to `page_key`, `q_bucket`, and `page_log_tau`.
3. **Random balanced & rank-stratified layouts**:
   - Verify training `random_balanced` partition is strictly independent of `valid_terminal_ids` and payload mutations.
   - Verify M7 counterfactual twins receive **identical** physical page assignments under `random_balanced_pages` and `rank_stratified_pages`.
   - Verify `rank_stratified_pages` places exact `t_limit // 2` low-rank and `t_limit // 2` high-rank keys on each page.
4. **Relational header layer**:
   - Exact FP32 equivalence between factored `_RelationalHeaderLayer` output and explicit 5D `sum_j A_ij (V_j + R_ij v_eq)` to **`atol=1e-6`**.
   - Padding invariance (`< 1e-5`).
   - `_public_header_roles` yields `R[7, 10] == 0` on aliasing s1 vs `1` on aliasing s2, `R[1, 2] == 0` on duplicated node `C`, and cleanly finds repeated `GROUP` tokens in a 17-token 4-premise header without hardcoded indices.
5. **Role-specific query/header matching**:
   - Exact `0.0` penalty when `q_scope == k_scope` and `q_entity == k_entity` (score relative to `NULL` unchanged).
   - Positive penalty on scope mismatch (`conflicting_scopes_s2`).
   - Correctly strips leading `CONFIRM (15)` token.
   - Zero penalty on `F1`, `F1 isolated`, and capacity samples.
   - Zero host-mask / `is_valid_gt` / payload leakage (`G0 == 0.0`).
   - Parity across `forward_sample`, `forward_train_batch`, and `forward_eval_batch`.
6. `_revision` additive `paired_conflicting_scopes_acc`, `other_17_events_errors`, and `full_causal` `s1_selected_null_count is None`.
7. `train_week1b_v3.py` tiny CPU smoke (1u -> resume 2u for `c4_rtr`, verifying `dir_grad_norm`, `bucket_tau`, `lambda_scope`, `lambda_entity`, `eq_bias_abs_mean`, and `cfg` roundtrip).
