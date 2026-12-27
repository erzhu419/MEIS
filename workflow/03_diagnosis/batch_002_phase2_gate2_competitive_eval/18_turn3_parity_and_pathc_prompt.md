# Neon Surgical Harness — Batch 002B (Turn-3 Approved Parity Repairs, Gate 2 Integrity Fixes & Modified Path C)

You are implementing the exact Turn-3 `CONDITIONAL GO` engineering specification approved by ChatGPT Web `6.3 Astra Pro` (`workflow/03_diagnosis/batch_002_phase2_gate2_competitive_eval/03_web_diagnosis.md`) and triaged by Neon (`17_neon_triage_web_turn3.md`).

**Language Requirement**: All code, docstrings, comments, and your final report MUST be written strictly in **English**.

## 1. File Whitelist (STRICT — Do NOT Edit Outside This List)
- `remapkv/phase2_models.py`
- `remapkv/phase2_experiment.py`
- `remapkv/tests/test_phase2.py`
- Regenerated smoke ledgers ONLY: `remapkv/runs/phase2_gate2/smoke_standard_revision_route_only_4096.json` and `remapkv/runs/phase2_gate2/smoke_residual_contention_route_only_4096.json`

**Hard Anti-Drift Ban**:
- DO NOT modify `remapkv/phase2_benchmark.py`, Batch 001 files (`remapkv/core.py`, `remapkv/benchmark.py`, `remapkv/phase1_experiment.py`, `remapkv/tests/test_gate0_math.py`, `remapkv/tests/test_benchmark_phase1.py`), or any frozen MEIS v1 file.
- DO NOT launch the full 3-seed pilot or 16K confirmation (only run pytest, smokes, and a quick standalone Stage C1 warmup unit verification).

## 2. Exact Required Changes

### A. `remapkv/phase2_models.py` — Symmetric Architectural Parity (With Ablation Toggles)
1. **`RecurrentMixer.__init__`** & **`Phase2Model.__init__`**:
   - Add boolean kwargs `full_admission: bool = True` and `use_read_norm: bool = True` (plumbed from `Phase2Model` into `RecurrentMixer` and also preserved in `offset_and_lag_sweep` / `eval_mode_s` replay clones!).
   - **Full-Width `A3`/`A4` Admission (when `self.editable and full_admission`)**:
     - Replace the 32-dim per-head bottleneck with:
       - `self.admission_ctx = nn.Linear(width, width)` (128 -> 4*32, full-width context projection computed ONCE per token across the sequence in `forward()` and reshaped to `(b, heads, L, dim)`!),
       - `self.admission_stats = nn.Linear(3, self.dim, bias=False)` (shared projection of `[support, response, innovation]`),
       - `self.admission_out = nn.Linear(self.dim, 1)` (shared scalar logit head),
       so `h_{t,j} = W_x^{(j)} x_t + W_s [f_sup, s_resp, delta]`, `logit_{t,j} = w^T SiLU(h_{t,j}) + b`.
     - When `full_admission=False`, retain the original per-head `self.admission = nn.Sequential(nn.Linear(self.dim + 3, self.dim), nn.SiLU(), nn.Linear(self.dim, 1))` so the Stage-1 2×2 factorial runs cleanly!
     - Keep `A3` and `A4` **byte-identical** (`state_dict()`, module types, `resource_profile()`), keep `A3/A4` unit-normalized `v` (`signed_norm(v)`) intact, and keep `A7` `write.bias = -4.5` intact.
   - **Symmetric Read Normalization (`use_read_norm`)**:
     - When `use_read_norm=True`, attach `self.read_norm = nn.RMSNorm(self.dim)` on **ALL recurrent arms** (`A1, A2, A3, A4, A7`) and apply `r = self.read_norm(r)` in `project(reads)` before `self.out(gamma * ...)`.
     - When `use_read_norm=False`, apply `read_norm` ONLY if `not self.editable and not self.slots`? NO — make `use_read_norm=False` cleanly disable `read_norm` on the instantiated model (so `A4` with `use_read_norm=False` runs the exact fixed-gain linear-theory / original-scale control!).
   - **`resource_profile()` Accounting**:
     - Charge `self.admission_ctx` (`Linear(width, width)`) **ONCE** (it is already counted once in `dense_macs`), and charge `self.admission_stats` and `self.admission_out` `heads` times (per head)!
     - Verify `A3/A4` trainable params are `~556.6K` (within `+2.9%` of `A2 = 541.0K`, well inside the `±8%` budget cap, and `A2/A3/A4/A7` all within `±3.5%`!).
   - **Standalone Architecture-Neutral Reader (`StandaloneCopyReader` or clean helper)**:
     - Add a lightweight `StandaloneCopyReader(d_model, n_heads, ffn_hidden, local_window, page_size)` (or a `Phase2Model` shared-parameter whitelist `SHARED_READER_PREFIXES` + standalone forward with **ZERO** recurrent mixer and **ZERO** `A4` dependency!) used by Stage C1 warmup.
     - Specifically, `StandaloneCopyReader` holds ONLY the exact shared non-recurrent parameter modules present identically across ALL 6 arms (`A0, A1, A2, A3, A4, A7`): `embedding`, `second_norm`, `reader`, `second_ffn`, `final`, `payload` (note: `first_norm` and `first_ffn` do NOT exist on `A0/A1`, so keep them strictly OUTSIDE the shared warmup whitelist!).
     - During Stage C1 1-page copying, given a single 16-token random page `[REC_OPEN, id1, id2, REC_SEP, b0, b1, b2, b3, filler...]` and a query token `QUERY_CLOSE` at the end of a short 20-token sequence (1 page + 4-token query), compute `z = second_norm(embedding(tokens))`, archive `(k_sem + role, v_sem)` from the single page (with raw byte embeddings at `4:8`, matching `Phase2Model._run` line 585 exactly!), compute `q = reader.remote_q(z[:, -1:]) + query_perturbation` (where `query_perturbation` is an optional random zero-mean perturbation with realistic L2 scale matched to `||q||`, e.g., sampled during training so `reader` learns an orthogonal byte-slot subspace `[u_h; b_h]` immune to arbitrary address-direction shifts!), attend inside the single page, pass through `fuse`, `mix`, `second_ffn`, `final`, `payload` -> 4×256 byte logits!
     - Export a verified `shared_reader_state_dict(standalone_model)` and `load_shared_reader_state_dict(phase2_model, shared_state)` helper that loads ONLY the exact whitelisted keys (`embedding`, `second_norm`, `reader`, `second_ffn`, `final`, `payload`) and returns a deterministic SHA-256 hash of those tensors!
   - **Also check `test_mode_s_replay_matches_batch001_sequential_reference`**:
     - Note that `core.py`'s `mode_s_forward` takes a custom `admission(features, support, response, innovation)` callable and has NO `read_norm`. Update that test cleanly to instantiate `_small_model("A4", chunk_size=1, full_admission=False, use_read_norm=False)` (or test BOTH legacy Mode S parity AND full-admission Mode S parity!) so Mode S exactness against `core.py` stays 100% verified!

### B. `remapkv/phase2_experiment.py` — Gate 2 Integrity Fixes & Modified Path C
1. **Gate 2 Integrity Fixes (`gate2()`, `_metrics()`, `load_prior()`)**:
   - **Fix route-switching bug**: Require the **same route** at both 4K and 16K:
     ```python
     same_route_pass = (
         (prior.get("quality_route") and report["quality_route"])
         or (prior.get("efficiency_route") and report["efficiency_route"])
     )
     ```
     Update `prior` check so `GATE2_CONFIRMED_PASS` fires ONLY if `same_route_pass` is True, and `GATE2_CONFIRMED_STOP` fires when both lengths are eligible and `not same_route_pass` (with valid latency)!
   - **Add `residual_contention` local-probe non-inferiority guard**:
     - When `regime == "residual_contention"`, compute `local_probe_difference_pp = _summary([100 * (x - y) for x, y in zip(local["A4"], local[arm])])` for each competitor `arm in COMPETITORS`.
     - Require `local_probe_difference_pp["mean"] >= -1.0 - 1e-10` (within 1 pp non-inferiority on `local_probe_accuracy`) inside BOTH `quality_route` and `efficiency_route`! Record `local_probe_difference_pp` and `local_noninferiority` in `report["comparisons"][arm]`.
   - **Add $P(Y \mid H)$ Decomposition & Common-Hit Copy Metric**:
     - In `_aggregate()` / `_metrics()` (and `gate2()`): report `conditional_copy_given_paired_pages` (`P(Y | H) = sum(Y & H) / sum(H)`, returning `None` if `sum(H) == 0` so there is never a NaN!). Notice `P(Y | H)` MUST be computed from pooled pair totals (`sum(paired_both_correct & paired_pages_both_correct) / sum(paired_pages_both_correct)`), NOT as mean of minibatch ratios!
     - Also keep `paired_pages_both_correct` ($P(H)$) and `paired_both_correct` ($P(Y)$) clearly reported.
   - **Extend `load_prior()`**: Verify matching `full_admission`, `use_read_norm`, `reader_warmup`, `lambda_a`, `soft_fraction`, `stratified_event` (defaulting cleanly for legacy JSONs without those keys so existing `test_gate2_*` tests stay compatible!).

2. **Modified Path C Support (All Arm-Symmetric, Zero Gold Leakage)**:
   - **CLI flags (with backwards-compatible defaults for existing `--smoke` / `--pilot` / `--confirm`)**:
     - `--full-admission` / `--no-full-admission` (default `True`)
     - `--read-norm` / `--no-read-norm` (default `True`)
     - `--aux-supervision` choices: `("route_only", "route_plus_event", "path_c", "short_binding")`
     - `--reader-warmup` (bool flag, default `False`; automatically enabled if user passes `--reader-warmup` or via dedicated `--standalone-reader-check` mode): runs Stage C1 `StandaloneCopyReader` warmup per seed (`steps=240, archives_per_batch=16, perturbation_scale=1.0`, verifying `>= 99.5%` held-out 4-byte exact copying on 256 fresh random 1-page examples WITH random query perturbations!), records `shared_reader_sha256` and held-out copy metrics, and loads the exact identical shared whitelist state into EVERY competing arm (`A0, A1, A2, A3, A4, A7`) for that seed!
     - `--lambda-a` (float, default `1.0`, weight on `L_QK + L_VA` when `aux_supervision == "path_c"` or `--lexical-align` is set)
     - `--lexical-align` (bool flag, default `False`; auto-enabled for `path_c`; allows running the exact Stage-3 `T1/T2/T3/T4` `Lexical × Soft-Routing` ablation cleanly from CLI!)
     - `--stratified-event` (bool flag, default `False`; auto-enabled for `path_c` and optional for `route_plus_event`): implements exact 3-group stratified event loss:
       `L_event = (mean_P(BCE) + mean_R(BCE) + mean_B(BCE)) / num_nonempty_groups`
       where `P = event_labels`, `R = candidate_mask & ~event_labels`, `B = ~candidate_mask`, and `candidate_mask = (tokens.roll(4, 1) == BIND_OPEN) | (tokens.roll(4, 1) == RULE_OPEN)`.
     - `--soft-fraction` (float in `[0, 1]`, default `0.0` for `route_only`/`route_plus_event`, `0.6` for `path_c`): uses `soft_routing=True` for `step < int(steps * soft_fraction)` and `soft_routing=False` (hard `K=1`) for the remainder of training, while ALL scored evaluations remain strictly hard `K=1` raw-token inference!
   - **Self-Supervised Lexical Alignment (`lexical_alignment_losses`, ZERO Gold Leakage)**:
     - Uses ONLY raw `batch.tokens`, `batch.query_positions`, `batch.num_pages`, `qkv` projections, `memory.read_norm` (if enabled), `memory.out`, and `out.addresses` — NEVER reads `batch.gold_pages`, `batch.gold_payloads`, `batch.event_labels`, or world index!
     - Candidate positions `cand = (tokens.roll(4, 1) == BIND_OPEN)` (static-shape compatible for CUDA Graphs via `topk` or masked tensor ops with fixed max candidates `K_cand`, e.g., `K_cand = min(tokens.size(1) // 8, 256)`, zero `.nonzero()` dynamic shapes so **4K CUDA Graph capture STILL WORKS at 16× speed**!!).
     - **CRITICAL CUDA GRAPH REQUIREMENT**: Do NOT use `.nonzero()` inside `lexical_alignment_losses`! Use fixed-shape masked tensors (e.g., `cand_idx = cand.int().topk(k_max, dim=1).indices` + `cand_valid = cand.gather(1, cand_idx)`) so `train()` with `path_c` / `--lexical-align` / `--soft-fraction` STILL captures and replays `torch.cuda.CUDAGraph` at 4K (both soft-routing bucket and hard-routing bucket)!
     - **`L_QK`**: Match query `(alias, rel)` at `query_positions` against EVERY candidate `BIND_OPEN` clause's `(alias, rel)` (valid AND rejected symmetrically!), computing balanced MSE between normalized per-head cosine similarity `q_h · k_h` and binary lexical equality `same_subj`!
     - **`L_VA`**: Match EVERY candidate `BIND_OPEN` clause's raw `(id1, id2)` against the archive headers `tokens[:, :P*16].view(B, P, 16)[:, :, 1:3]` (pure raw token equality!). Project `v` at those candidate positions through the arm's own output readout path (`signed_norm(v)` for `A3/A4`, `read_norm` if enabled, `memory.out`, and for residual arms `A2/A3/A7` through `remote_q(second_norm(first_ffn(...)))` — wait: check `A1` parallel arm, `A1` has no `first_ffn` so skip `L_VA` or apply `remote_q`? For `A1`, `delta` is added to output not `q_tilde`, so only apply `L_QK` on `A1`, and apply both `L_QK + L_VA` identically on all serial arms `A2, A3, A4, A7`!). Score against `out.addresses` via cross-entropy toward the lexically matching archive page index (masked by `cand_valid & page_found`)!
     - Verify `L_QK` and `L_VA` are **100% invariant** to perturbing `batch.gold_pages`, `batch.gold_payloads`, `batch.event_labels`, and symmetric across valid/rejected clauses!

### C. `remapkv/tests/test_phase2.py` — Full Regression & New Integrity Tests
Add tests verifying:
1. `A3`/`A4` full-width admission + `read_norm` parity, exact `A3 == A4` state-dict & resource-profile match, all 4 serial arms within `±8%` params (`A3/A4` within `±3.5%` of `A2`), and `full_admission=False` / `use_read_norm=False` toggles work cleanly.
2. `StandaloneCopyReader` has ZERO recurrent parameters, loads cleanly into ALL 6 arms (`A0, A1, A2, A3, A4, A7`) with identical SHA-256 across arms, and preserves exact `0.0` payload-swap routing invariance.
3. `gate2()` REJECTS cross-length route switching (4K Quality PASS + 16K Efficiency PASS -> `GATE2_CONFIRMED_STOP`, NOT pass!), enforces `residual_contention` `<= 1.0 pp` local-probe non-inferiority, and computes pooled `conditional_copy_given_paired_pages` ($P(Y \mid H)$) accurately (returning `None` when `H=0`).
4. Stratified 3-group event loss `(P, R, B)` handles empty groups safely and gives equal weight across `512`, `4096`, and `16384`.
5. `lexical_alignment_losses` (`L_QK + L_VA`) is finite, differentiable, static-shape, and **strictly independent** of `gold_pages`, `gold_payloads`, and `event_labels`.
6. CUDA Graph equivalence matrix passes for BOTH `route_only` AND `path_c` (with `soft_fraction=0.5`, `stratified_event=True`, `lexical_align=True`) across `A2`, `A4`, `A7`!

## 3. Required Verification Commands & Report
1. Run `/usr/bin/python3 -m pytest remapkv/tests/ -q` — ALL tests MUST pass (`0` failed, `0` skipped).
2. Run a quick CUDA verification of Stage C1 standalone reader warmup (`--standalone-reader-check --device cuda`, checking `>= 99.5%` held-out 4-byte exact copying WITH random query perturbations!).
3. Regenerate BOTH 4K CUDA smoke ledgers (`standard_revision` and `residual_contention`) and verify zero regression (`gate2.status == "HOLD"`).
4. Verify zero modifications outside the whitelist (`phase2_benchmark.py` unchanged SHA-256, Batch 001 `9/9` unchanged, frozen MEIS v1 `741/741` unchanged).
