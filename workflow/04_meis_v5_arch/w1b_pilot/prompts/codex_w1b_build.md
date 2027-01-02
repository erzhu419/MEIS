# Codex Harness Prompt — MEIS v5 Week-1b Three-Arm Repair Pilot Build

Please respond strictly in **English**.

You are implementing the approved **MEIS v5 Week-1b three-arm repair pilot** (Turn-2 ruling `workflow/04_meis_v5_arch/w1_regime_s/03_web_turn2_reply.md`, triage `workflow/04_meis_v5_arch/w1b_pilot/00_triage_decision.md`) inside `/home/erzhu419/mine_code/MEIS/.meis_v5_wt` on branch `meis-v5-hegel-attention`.

## 1. Strict File Whitelist & Anti-Drift Ban

You may create or edit **ONLY** these 6 files:
1. `meis_v5/contracts.py`
2. `meis_v5/benchmarks/f3_atms_revision.py`
3. `meis_v5/arms.py`
4. `meis_v5/eval_regime_s.py`
5. `meis_v5/train_week1b.py` *(new file)*
6. `tests/v5/test_week1b_pilot.py` *(new file)*

**HARD BAN — ZERO modifications allowed** to any other file, including:
- Frozen paths (`remapkv/`, `hegelkv/`, `paper*/`, `phase*/`, `Assumption-Agent`)
- `workflow/04_meis_v5_arch/w1_regime_s/`
- `meis_v5/train_regime_s.py`, `meis_v5/aggregate_regime_s.py`, `meis_v5/data_mix.py`, `meis_v5/config.py`, `meis_v5/backbone.py`, `meis_v5/atms.py`, `meis_v5/benchmarks/__init__.py`, `meis_v5/benchmarks/f1_binding.py`, `meis_v5/benchmarks/f2_interference.py`
- Any existing test file in `tests/v5/` (ALL 72 existing tests MUST continue to pass with zero regressions!).

## 2. Exact Engineering Requirements

### A. `meis_v5/contracts.py`
- Add two optional fields with default `None` to `MemoryContext`:
  - `query_scope_id: str | None = None`
  - `query_entity_id: str | None = None`
- Keep all other dataclasses and defaults unchanged.

### B. `meis_v5/benchmarks/f3_atms_revision.py`
- In `make_f3_sample`, when `tier == "typed"`, pass `query_scope_id=str(query_scope), query_entity_id="C"` to `MemoryContext(...)`.
- When `tier == "learned"`, leave `query_scope_id=None, query_entity_id=None` and `eligible_mask=(True,) * len(records)` (completely unfiltered inference!).
- Keep `is_valid_gt=name in live` on every `StructuredRecord` (for training BCE & eval metrics only).
- Do NOT change `F3_STEPS`, `_graph`, `phi_b`, `generate_f3_eval_set`, `make_c3_capacity_sweep`, or any RNG draws!

### C. `meis_v5/arms.py` — P0-1, P0-2, P0-3 & Differentiable `forward_train_batch`
Implement all three Turn-2 P0 fixes cleanly inside `_MemoryReader` / `_RegimeS`:

1. **P0-2 — Decoupled `policy_eligible` vs `gt_valid` + Sequence-Aware Relational Header Encoder**:
   - In `_permissions(memory, ablation)`:
     - Return `(gt_valid, allowed)` where `gt_valid = tuple(r.is_valid_gt for r in records)` (used ONLY for training BCE `valid_targets` and NEVER read by forward routing/eligibility/attention!).
     - `verified = memory.eligible_mask or compute_record_eligibility(records, graph)`.
     - On `typed` tier (`memory.graph is not None` and `memory.query_scope_id is not None` / `memory.query_entity_id is not None`), if `ablation not in ("no_quarantine", "lww", "shuffle_proofs")`, also enforce the public query scope/entity filter when checking terminal eligibility? **CAREFUL**: do NOT hide invalid/off-scope records from `valid_logits`/`valid_targets` BCE supervision during `inspected` header scoring — keep `allowed = verified` for the general graph closure check, and apply public query scope/entity matching (`r.scope_id == memory.query_scope_id and r.entity_id == memory.query_entity_id`) strictly to terminal candidate selection when `memory.graph is not None and memory.query_scope_id is not None and memory.query_entity_id is not None and ablation not in ("no_quarantine", "lww", "shuffle_proofs")`. Note: on `learned` tier, `memory.graph is None`, `query_scope_id is None`, `eligible_mask` is all-True, so the learned forward policy NEVER sees ground-truth closure or scope/entity filter!
   - Check `is_valid_gt` default on `StructuredRecord` (`True`): verify F1 (`is_valid_gt=True`), F2 (`is_valid_gt=True`), and F3 (`is_valid_gt=name in live`) all give exact BCE targets! (And preserve `shuffle_proofs` / `no_quarantine` / `lww` ablation semantics.)
   - **Sequence-aware intra-header encoder + 2-round payload-blind inter-header relational self-attention** on `_MemoryReader` (shared identically across `c1_sparse`, `c1_diff`, `c2_fixed`, `direct_ptr`, `c4_rtr` so `direct_ptr` and `c4_rtr` stay parameter-matched!):
     - Keep `self.addr = nn.Linear(cfg.d_model, cfg.address_dim, bias=False)` (or project from `cfg.d_model -> cfg.address_dim` cleanly) so existing param shapes remain reasonable, and add compact payload-blind header encoder modules (`d_addr = cfg.address_dim`, e.g., `128`):
       - **Sequence-preserving intra-header encoding**: encode each header's `header_token_ids` (NEVER `payload_token_ids`!) with learned positional embeddings (e.g., `max_hdr_len = 64` or sinusoidal/RoPE-free `nn.Embedding(64, d_model)` clamped cleanly, or project `d_model -> d_addr` then a lightweight learned position embedding + attention/GRU/1-layer mean+pos pool — a compact 1-step `d_addr` learned position embedding + residual self-attn or `nn.Linear` + mean-pool works super fast and preserves token order AND `(EDGE, premise, group)` clause bindings!). Even cleaner and faster: map `header_token_ids` with tied `embedding.weight` -> project to `d_addr` -> add learned position embedding `hdr_pos` `[1, max_pos, d_addr]` (or handle `len > max_pos` via modulo/clamp or sinusoidal) -> 1 lightweight intra-header attention/Conv1d(k=3) + mean-pool to `[N_hdr, d_addr]` (or `max_pool + mean_pool` concatenated? Keep simple & fast: `emb -> addr_proj -> + pos_emb -> depthwise/pointwise residual or self-attn -> mean pool -> LayerNorm`).
       - **2-round payload-blind inter-header relational self-attention**: operate STRICTLY over the inspected header representations (`[N_inspected, d_addr]`, **NEVER reading `payload_token_ids`** and **NEVER reading uninspected headers**!). Two pre-norm residual MHA blocks (e.g., 4 heads, `d_addr=128`, FFN `2*d_addr` with SiLU) over the inspected header set!
       - **CRITICAL `G0` / `G1` & `direct_ptr` Ceiling Check**:
         - On `F1 isolated_access`, `direct_ptr` MUST still only inspect the 16 terminal headers (never `resolver`), so inter-header self-attention sees only those 16 terminals and CANNOT leak `resolver` (respecting `12.11%` ceiling!).
         - On `F2 M6` / `_payload_probe`, header encoder reads ONLY `header_token_ids`, so substituting unselected/competitor payloads MUST yield `rejected_payload_max_abs_diff == 0.0`!
         - In `c4_rtr`, Pass 1 inspects `bindings` (`<= 8` headers), Pass 2 inspects `terminals` (`<= 8` headers). Run the 2-round relational encoder on the currently inspected header set (for `valid_logits` and `pass2` scoring, run on `inspected = sorted(keys)` — strictly payload-blind and only over headers actually opened by the budget!). Keep it consistent between `forward_sample`, `forward_eval_batch`, and `forward_train_batch`!

2. **P0-3 — Explicit `NULL` Terminal Candidate + Learned `NO_SUPPORT` Value Representation**:
   - On `_MemoryReader.__init__`:
     - Add `self.null_key = nn.Parameter(torch.zeros(cfg.address_dim))` (or `normal_(std=0.02)`) or `self.null_logit = nn.Linear(cfg.address_dim, 1)` (Wait: `s_null = (conditional @ self.null_key) / scale` is super clean and parameter-symmetric!). Also add `self.null_value = nn.Parameter(torch.zeros(1, cfg.d_model))` (init `normal_(std=0.02)`).
   - Enable the explicit `NULL` candidate in terminal softmax/argmax **when `not competing` (`F2 c1_sparse/c1_diff` keeps `k=16` competing values unchanged without dropping records into `NULL`)**:
     - Specifically, append `s_null` as the last logit (`index = len(terminals)`) to the terminal score vector (`scores_with_null = cat([scores, s_null], dim=-1)`), masked as always-eligible (`True`).
     - Wait: **CHECK existing Week-1a tests (`tests/v5/test_backbone_and_causality.py`, `test_eval_panels.py`, etc.)!** Make sure adding `null_key`/`null_value` does NOT break any existing unit tests expecting `selected_terminal_indices` to be non-empty when `valid_terminal_ids` exists or expecting exact param count assertions (let's check existing tests before editing? Wait — we have read access, always check existing assertions on `count_params()` or `selected_terminal_indices`!).
     - When `NULL` wins argmax (OR when zero terminal records are eligible/allowed): set `selected_terminal_indices = ()`, `selected_null = True` (in `extras["selected_null"] = True`), and feed `values = self.null_value` (`[1, d_model]`, `eligible = [True]`) into `self.cross_attention(...)` (with `distractors = [False]` if `diff_lambda is not None`, `prior = None`)!
     - **Important**: On `teacher_route=True` (training-only copy supervision): if `memory.valid_terminal_ids` is non-empty, feed `encode_values([gold_record])`; else (unsupported F3 world) feed `self.null_value`!
     - **Important**: On `F3` aliasing (`C = A | B` vs `C = A & B` with `A` revoked, `B` alive): `C = A | B` has `valid_terminal_ids=("C",)` -> retrieves `C` (or supervised toward `C`); `C = A & B` has `valid_terminal_ids=()` -> supervised toward `NULL` -> feeds `self.null_value` (NO payload from `B`!), producing **provably distinct** reader inputs!
     - **Important**: On `_payload_probe` (`G0`), if `selected_null=True`, `out.selected_terminal_indices == ()`, substituting unselected terminal payloads cannot change `headers` or `null_value` -> `rejected_payload_max_abs_diff == 0.0`!

3. **P0-1 — Independent Stage-Wise Route Supervision + Gold-Bucket Auxiliary Fine CE**:
   - In `_MemoryReader._resolve(...)`:
     - Add optional kwarg `supervise_fine_on_gold_bucket: bool = False` (used during training in `forward_train_batch` when `route_loss` is requested; default `False` on eval!).
     - **Stage 1 (`L_bind`)**: Compute binding CE ONLY when the sample genuinely has intermediate binding records (`has_binding_stage = any(r.role == "binding" for r in records)` and `two_pass` and `bool(memory.valid_binding_ids)` and at least one valid binding is in `bindings`). Note: this **suppresses artificial binding CE on F2 and F3** (where all records have `role="terminal"`), AND **preserves binding CE on `c2_fixed` even when the target terminal fell outside `c2_fixed`'s 8-terminal shortlist**!
     - **Stage 2 (`L_bucket`)**: When `bucket_keys is not None` and `memory.valid_terminal_ids` is non-empty, compute CE over pages/buckets targeting the page(s) containing any `valid_terminal_ids` (using `logsumexp` over valid pages if multiple valid terminals exist across pages, using the `conditional` address conditioned on the **gold binding** during training if `has_binding_stage`!).
     - **Stage 3 (`L_terminal`)**:
       - If `memory.valid_terminal_ids` is non-empty:
         - Find `gold_terminals_in_page`.
         - If `supervise_fine_on_gold_bucket=True` and `bucket_keys is not None` and no gold terminal is in the naturally chosen page: pick the gold page (training-only auxiliary fine CE!), run the exact same fine-scoring (`fine_scores_with_null`) on that gold page's records (updating `keys`/relational encodings strictly in a local auxiliary copy without mutating the natural inference choice `out["selected_terminal_indices"]`!), and compute `-logsumexp(lp_gold_terminals)`.
         - Otherwise compute `-logsumexp(lp_gold_terminals)` over the active terminal shortlist + `NULL`.
         - (For `c2_fixed`, if target terminal is outside shortlist, omit only Stage 3 while keeping Stage 1!)
       - Else (unsupported world, e.g., revoked F3): supervise **`NULL`** directly (`-lp_with_null[-1]`)!
     - Combine as: `route_loss = mean(applicable stage losses)` (only averaging stages that actually fired for that sample; return `None` if no stage applied).
     - Expose `out["route_stage_losses"]` or `extras["route_stage_losses"]` dict (`bind`, `bucket`, `terminal`) AND `extras["fine_bucket_aux_used"] = bool` so tests can verify nonzero fine-address gradients even when the natural bucket missed!
     - **CRITICAL**: Natural inference (`out["selected_terminal_indices"]`, `out["selected_null"]`, `out["extras"]["bucket_index"]`) MUST NEVER touch `gold_bucket`, `valid_binding_ids`, `valid_terminal_ids`, `valid_paths`, or `is_valid_gt`!

4. **Differentiable `forward_train_batch(self, samples, *, teacher_route=True, microbatch_size=8)` on `_RegimeS`**:
   - Supports `full_causal`, `direct_ptr`, `c4_rtr` (and cleanly works on other arms if called).
   - Must stay **100% differentiable** (NO `@torch.inference_mode()`, NO `.detach()` on activations/scores/values/null_value).
   - Chunks `samples` into batches of `<= microbatch_size` (`8`), pads `ids` right-side with `PAD_ID` and creates isolated row `segments` (identical rule to `forward_eval_batch`, ensuring zero cross-row leakage!).
   - For `full_causal`: runs `encode_prefix_batch` -> `finish_suffix_batch` gathering answer positions (or full logits if needed), returning per-sample `(answer_logits, route_loss, valid_logits, valid_targets, extras)` list!
   - For `direct_ptr` / `c4_rtr`:
     - Runs `encode_prefix_batch(..., stop_after_layer=self.cfg.cross_attention_after_layer)` ONCE per microbatch.
     - Computes `q_anchors`, `first_all`, `valid_q_all`, `q2_all` batched.
     - For each row `b`, runs `self.reader._resolve(..., precomputed=..., eval_only=False, supervise_fine_on_gold_bucket=True)` (keeping headers/validity/route scores fully differentiable!). Note: if `teacher_route=True`, choose `selected_records = [gold_terminal_record]` if `valid_terminal_ids` non-empty else `use_null = True`; if `teacher_route=False`, use natural `selected_terminal_indices` / `selected_null`.
     - Note on **oracle isolation**: `teacher_route=True` MUST NEVER leak `gold_terminal` into `route_loss`, `valid_logits`, or `selected_terminal_indices`; it affects ONLY the value tensor passed into `cross_attention` for `answer_loss`!
     - Batch-encode all selected payload spans across the microbatch in ONE `self.backbone.encode_chunks` call (staying differentiable!).
     - Run batched `self.reader.cross_attention` (handling rows with `use_null=True` by passing `self.reader.null_value` `[1, d_model]`), apply per-row `doc_ids` mask on `delta`, assemble `x_post`, and run `finish_suffix_batch` gathering ONLY each row's answer positions (`[ans_pos]`!).
     - Return a clean list of per-sample dicts/namedtuples containing `answer_logits [n_ans, V]`, `answer_targets [n_ans]`, `route_loss`, `valid_logits`, `valid_targets`, `selected_terminal_indices`, `selected_null`, `extras`.
   - Also keep `forward_sample` and `forward_eval_batch` 100% consistent with the new header relational encoder & explicit `NULL` action (so `test_batched_eval_exact_equivalence_all_9_arms` passes 100%!).

### D. `meis_v5/eval_regime_s.py`
- Add optional kwargs to `evaluate_model`:
  - `eval_benchmark_seed: int = EVAL_BENCHMARK_SEED`
  - `run_long_probes: bool = True` (when `False`, skip `_long_probe` 16K/32K and set `eval_16k_ok=None, eval_32k_ok=None`)
  - Use `eval_benchmark_seed` in `args`, `_capacity`, and `"eval_benchmark_seed"` field in output JSON.
- Inside `_revision(...)` (for BOTH `typed` and `learned` tiers, **preserving ALL existing keys and whole-family 21-decision exact metrics!**):
  - Add per-tier event-level metrics under `result[f"{tier}_events"]`:
    - `n_events`, `event_acc`, `supported_acc`, `supported_n`, `unsupported_acc`, `unsupported_n`, `balanced_acc` (`mean([supported_acc, unsupported_acc])` when both non-empty), `abstain_on_supported_rate`, `abstain_on_unsupported_rate`, `survival_acc` (`case == "alternative" and step in (2, 3)`), `revocation_acc` (`not sample.meta["supported"]`), `restoration_acc` (`case == "alternative" and step in (6, 7)`), `aliasing_acc` (`case == "aliasing"`).
  - Read `ABSTAIN_ID` from `.benchmarks.f3_atms_revision`.
  - Add `null_selected` tracking only if convenient; do NOT break any existing key assertion in `test_eval_panels.py` or `test_train_eval_smoke.py`.

### E. `meis_v5/train_week1b.py` (new file)
Implement the exact locked Turn-2 Week-1b 3-arm pilot trainer:
- **Exact CLI flags**: `--arm {full_causal,direct_ptr,c4_rtr}`, `--seed` (default `501`), `--data-dir`, `--out-dir`, `--ckpt-dir`, `--resume-from`, `--updates` (default `512`), `--lr-total-updates` (default `512`), `--eval-every` (default `64,128,256,512`), `--dev-families` (default `128`), `--dev-seed` (default `202702`), `--microbatch-size` (default `8`), `--tiny`, `--keep-opt-ckpt`, `--overhead-gpu-h` (default `0.75`).
- **Exact per-update composition (`build_update_samples(step, ...)`)**:
  - `1` FineWeb-Edu sequence (`4096` tok; `128` tok when `--tiny`), drawn reproducibly from `fineweb_train.bin` (with synthetic fallback when `--tiny` and `data_dir is None`).
  - `16` F1 std (`split="train"`, `seq_len=None`, `depth in [1,2]` counterbalanced via `make_f1_sample`).
  - `8` F1 isolated (`split="train"`, `seq_len=None`, `family_index = 1_000_000 + ...` via `make_f1_isolated_access_sample`).
  - `32` F2 (`split="train"`, `seq_len=None`, `M1:12, M2:8, M3:4, M4:4, M5:4`, `M6:0, M7:0` via `make_f2_sample`).
  - `16` F3 (`8 typed` + `8 learned`, `split="train"`, `seq_len=None`, cycling deterministically through all 21 legal `(case, step)` pairs across `F3_STEPS`!).
  - Assert **exact `216` answer labels/update** (`64 + 8 + 128 + 16`)!
- **Loss & Optimization** (AdamW `lr=6e-4 -> 6e-5`, `warmup=32`, `cosine` over `--lr-total-updates`, `betas=(0.9,0.95)`, `wd=0.1`, `clip=1.0`, `bf16` autocast on CUDA):
  - `w_text = 0.25`, `w_synth_ntp = 0.0`, `w_answer = 0.45`, `w_route = 0.20`, `w_valid = 0.10`, `w_counterfactual = 0.0`.
  - Compute each loss component normalized by its **exact total denominator across the whole update** (accumulate `.backward()` per microbatch with `weight / total_denom` — single backward per microbatch, zero retained graph across microbatches!):
    - Precompute exact `text_tok_count` (`1` FineWeb seq) and `answer_tok_count` (`216`) before microbatches.
    - For `route` and `valid` (where total count across the update is known: `route_count` = number of synthetic rows with applicable route loss, `valid_count` = total inspected headers with validity targets), either run a cheap microbatch pass counting or compute `route`/`valid` loss mean per row/header and note: for exact independent global-update normalization without retaining graphs across microbatches, you can run the `1` text forward+backward first, then accumulate synthetic microbatches dividing `answer` by `216` and `route`/`valid` by exact pre-known row count (for `route`, each row's `route_loss` is already a mean over its applicable stages, so `route_sum / 72` — exact `72` synthetic rows/update! For `valid`, average BCE per row then divide by `72`, OR sum BCE over inspected headers divided by `n_inspected` per row then averaged over `72` rows — strictly deterministic, zero graph retention, independent of batching!).
  - Print `SCHEDULEURM_PROGRESS: {step}/{updates} loss=... text=... ans=... route=... valid=... wall_sec=...` every step.
  - Reuse `_sample_gpu` (with fixed `GPU-` UUID prefix!) and `_atomic_save` / `_rng_state` / `_restore_rng` from `train_regime_s.py` (import only, do NOT edit `train_regime_s.py`!).
  - Track `t_75` (75th-percentile `wall_sec` of final 32 updates) and `H_forecast = H_spent + ((lr_total_updates - step) * 3 * t_75 / 3600) + overhead_gpu_h`.
  - Dev evaluation at `--eval-every` (`[64, 128, 256, 512]`, `128` dev families, `dev_seed=202702`, `n_text_batches=8` or `2` when tiny, `run_long_probes=False`), writing `{arm}_s{seed}_step_{step}.json` and final `{arm}_s{seed}_result.json` + pilot gate check `P1–P7` summary fields!
  - Full exact `.opt.pt` save at steps `64, 96, 128, 256, 512` (and every 64 steps), `--keep-opt-ckpt` preserves `.opt.pt` for clean canary-to-512 resume!

### F. `tests/v5/test_week1b_pilot.py` (new file)
Implement ALL 8 mandatory Turn-2 CPU checks (Section 4.1) + tiny end-to-end resume smoke:
1. `test_batched_vs_independent_logits_and_grads`: for `full_causal`, `direct_ptr`, `c4_rtr` (`ModelConfig.tiny()` FP32), `forward_train_batch(samples, teacher_route=True)` matches independent per-sample forwards on valid answer logits AND parameter gradients (`rtol=1e-4, atol=1e-5`).
2. `test_exact_216_answer_labels_per_update`: `build_update_samples` yields exact `73` worlds (`1+16+8+32+16`), `216` answer labels, `8 typed + 8 learned` F3 worlds, and cycles all 21 legal `(case, step)` pairs across updates!
3. `test_zero_cross_row_payload_leakage_in_train_batch`: perturbing row 1's payload tokens inside a multi-row `forward_train_batch` changes row 0's answer logits and `route_loss` by **exact `0.0`**.
4. `test_gold_bucket_auxiliary_ce_nonzero_grad_on_miss`: construct or find a `c4_rtr` F1 sample where the natural bucket misses the gold terminal (e.g., perturb `q1` / `bucket_keys` so argmax picks the wrong page); verify `extras["fine_bucket_aux_used"] is True`, `route_loss` is finite, and fine-addressing parameters (`addr` / `q2` / `binding`) receive nonzero gradient!
5. `test_learned_f3_decoupled_validity_targets`: on `learned` F3 samples, verify `valid_targets` contains BOTH `0.0` and `1.0` (e.g., on `alternative` step 2 / `chain` step 2) while `memory.eligible_mask` is all-`True` and `query_scope_id is None`.
6. `test_f3_aliasing_pair_null_distinct_reader_input`: on `aliasing` step 1 (`C = A | B`) vs step 2 (`C = A & B`, `A` revoked, `B` alive), verify `typed` tier yields `valid_terminal_ids == ("C",)` vs `()` and `NULL`/`NO_SUPPORT` produces provably distinct reader inputs and zero payload exposure from `B` in step 2!
7. `test_oracle_metadata_isolation_at_inference`: stripping or corrupting `valid_binding_ids`, `valid_terminal_ids`, `valid_paths`, and `is_valid_gt` on a copy leaves natural inference (`eval()` / `forward_sample`) logits and `selected_terminal_indices` unchanged (`max_abs_diff == 0.0`) on `direct_ptr` and `c4_rtr`.
8. `test_copy_alignment_g0_g1_and_week1b_tiny_resume`: verify 4-digit shifted answer alignment, `G0` (`rejected_payload_max_abs_diff == 0.0`), `G1` (`max_abs_diff == 0.0`) on `full_causal`, `direct_ptr`, `c4_rtr`; verify `train_week1b.py --tiny` runs updates `1..2`, saves `.opt.pt`, resumes to `4`, writes dev eval JSON with `typed_events` & `learned_events` (`balanced_acc`, `supported_acc`, `unsupported_acc`, `survival_acc`, `revocation_acc`, `restoration_acc`, `aliasing_acc`), and cleans up `.opt.pt`!

## 3. Verification Before Reporting Back
- Run local `python3 -m py_compile` on all 6 edited/created files.
- Verify `git status -s` and `git diff --stat` confirm ONLY the 6 whitelisted files changed (zero diff on frozen/Week-1a files).
- Note: Do NOT run GPU training or heavy `pytest` locally — report back with the exact files changed, diff stat, and concise summary (all 8 test names & key design decisions) so Neon can sync & run `pytest` on `jtl311linux` via `scheduleurm`!
