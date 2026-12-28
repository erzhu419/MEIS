# Neon Surgical Harness Prompt — Stage 0A v5 (Turn-8 Option A: Remote Updates, Hybrid Static+Dynamic Reader, Learned Block Pooling, Margin Route Loss, Preservation Training & Full State Diagnostics)

Please read all instructions carefully and respond strictly in **English**.

## Objective
Implement **Turn-8 Option A** (`workflow/03_diagnosis/batch_006_r03_code/07_web_turn8_diagnosis.md`, ratified in `04_triage_decision.md`) in `remapkv/regime2/` while preserving all lossless performance optimizations (FP32-exact gathered `sparse_attention`, FP64 Sherman-Morrison + checkpointed CUDA Graph writer, GPU 256-bit KV fingerprint, shared-archive `prefill_pair`, exact SHA-256 verification) and zero regressions to frozen assets.

## Strict File Whitelist (EDIT ONLY THESE 4 FILES)
1. `remapkv/regime2/stage0a_benchmark.py`
2. `remapkv/regime2/rope_adapter.py`
3. `remapkv/regime2/stage0a_runner.py`
4. `remapkv/tests/test_regime2_stage0.py`

### Forbidden Files (DO NOT TOUCH)
- `remapkv/phase2_benchmark.py` (frozen SHA-256 `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`)
- `remapkv/core.py`
- Any file outside the 4 whitelisted files above.

---

## Exact Required Changes

### Part 1 — Remote-Update, Zero-Shortcut, Balanced Benchmark (`remapkv/regime2/stage0a_benchmark.py`)

1. **Remote Out-of-Window Directives (`P0-A`, `Option A1`)**:
   - Place ALL archive records (`target` 3 slots, `unrelated` 3 slots, distractors) in the early remote archive region (pages `1 .. archive_region_end`, never on page 0).
   - Place a **genuinely superseded prior official binding** right after the archive records (still inside the shared `archive` identically for both `control` and `revision` worlds, e.g. `"Registry confirmation: Project {target} initially activated slot [{init_slot}], and Project {unrelated} initially activated slot [{unrel_slot}].\n"` — split-disjoint wording across `train`, `dev`, `test`!).
     - Thus in `control_doc`, the later official notice **reaffirms** `init_slot` (and rejects `rev_slot` or `third_slot`).
     - In `revision_doc`, the later official notice **genuinely supersedes** `init_slot` with `rev_slot` (and rejects `init_slot` or `third_slot`).
     - For `unrelated`, NO subsequent directive alters `unrel_slot`, AND `unrelated` ALSO owns **3 archive slots** (`{Alpha, Beta, Gamma}` or `{"Alpha", "Beta", "Gamma", "Delta"}` subset — specifically 3 distinct slots on 3 distinct remote pages, randomized independently of `target`!) so preservation is a genuine multi-slot lookup (not a trivial 1-record `[Delta]` shortcut!).
   - Place the **complete counterfactual directive block** (official notice + rejected notice, both fitting wholly on ONE dedicated remote page `directive_page`!) **STRICTLY AFTER the archive records AND STRICTLY OUTSIDE `local_window`**:
     - For production lengths (`seq_len >= 4096`): enforce **at least `1,024` intervening tokens** between the end of the directive page and the query (`seq_len - directive_end >= 1024`, i.e., `directive_page` is at least `512` tokens BEFORE `local_window` starts!).
     - Support balanced `near` vs `far` remote directive distance (`far` = earlier in the post-archive remote region, `near` = closer to the `1,024`-token boundary; ALWAYS `>= 1,024` tokens before query at 4K/16K; scaled proportionally for tiny 256/512 fixtures so `directive_page` is strictly `< (seq_len - local_window) // page_size` and strictly `> max(archive_record_pages)`!).
     - Verify `control_doc.prefix_ids[:control_doc.archive_len] == revision_doc.prefix_ids[:revision_doc.archive_len]` where `archive_len` runs up through the end of the shared pre-directive region (so `prefill_pair()` STILL shares everything before the directive page — `50%–75%` of the prefix — and produces 100% physically independent `Prefix` caches!).
     - Keep `local_window` filled strictly with clean non-numeric prose filler (ZERO directive leakage, ZERO payload leakage into `local_window`!).
   - Add exact page metadata fields to `World`:
     - `directive_page: int` (the exact remote page containing the counterfactual directives, identical in `control_doc` and `revision_doc`!)
     - `directive_start: int`, `directive_end: int` (token span `[directive_start, directive_end)` of the directive block)
     - `candidate_pages: tuple[int, int, int]` (sorted 3 remote pages of `target`'s 3 candidate records — **IDENTICAL** across `control_doc` and `revision_doc` so `composition_oracle` NEVER leaks which candidate is gold!)
     - `unrelated_gold_page: int` (exact remote page of `unrelated`'s active code)
     - `unrelated_candidate_pages: tuple[int, int, int]` (sorted 3 remote pages of `unrelated`'s 3 candidate records)
     - `archive_record_pages: tuple[int, ...]` (all remote pages containing archive records, for region-stratified writer admission diagnostics!).

2. **Eliminate ALL Semantic & Slot-Role Shortcuts (`P0-B`)**:
   - **Randomize slot roles per pair**:
     - Sample a balanced permutation `(init_slot, rev_slot, third_slot)` of `("Alpha", "Beta", "Gamma")` (NOT permanently `Alpha` = control!), and independently choose `(unrel_slot, unrel_d1, unrel_d2)` as a permutation of `("Alpha", "Beta", "Gamma")` (or 3 of `("Alpha", "Beta", "Gamma", "Delta")`) for `unrelated`!
     - Keep `target`'s 3 records + `unrelated`'s 3 records + remaining distractors shuffled uniformly across the archive region (`0` and `1` still placed in opposite halves on distinct pages, full spacer page at 4K/16K, `:\n` archive delimiter + `4`-digit CRC32-partitioned codes + `Code: ` assistant anchor preserved for `>= 90%` pretrained Qwen2.5 copy oracle!).
   - **Zero word-count or formatting separator (`abs(words - 13)` -> `50%`)**:
     - Across ALL 3 splits (`train`, `dev`, `test`), EVERY confirmed (`updates[0]`, `updates[1]`) AND EVERY rejected (`shams[0]`, `shams[1]`) template MUST:
       1. Start with the exact same neutral prefix `"Notice: "` (colon at zero-based index 6 — identical in every directive!).
       2. Have the **EXACT SAME WORD COUNT** (e.g., **13 words** exact for ALL 4 templates in a split, or matched identically across all 4 templates in each split!) AND closely balanced character/token lengths so **NO function of word count (`<`, `>`, `abs(words - c)`, ANY mapping from word count -> confirmed/rejected!) can exceed `50%` paired accuracy**!
       3. Remain 100% split-disjoint (zero cross-split template overlap) and crystal-clear English semantics for `Qwen2.5-1.5B-Instruct` (clear `"officially confirmed ... active slot"` vs `"rejected proposal ... do not use"` / `"denied request ... invalid"`).
     - Remember: both notices together MUST fit inside ONE 64-token `directive_page` (`len(encode(u + s)) <= 64`, easy with two 13-word notices ~18–22 tokens each = ~42 tokens `<= 64`!). Verify `directive_start // page_size == (directive_end - 1) // page_size == directive_page`!

3. **Balanced Small Panels & Independent Randomized Training Order (`P0-A`)**:
   - Do NOT index design cells via contiguous `(seed * 100000 + seq_len + index) % 256` (which broke 32-pair and 64-pair canaries into biased slices like cells `224..255`!).
   - Instead, map `index` through a **deterministic seeded balanced stratification** (`_design_cell(split, seed, seq_len, index)`):
     - Within each block of `32` consecutive indices (and nested blocks of `64`, `128`, `256`), permute a balanced fractional factorial / orthogonal array (e.g. a seeded random permutation within balanced 256-cell cycles, OR deterministic Gray/Sobol/Latin-balanced ordering over the binary factors `(sham_after, first_half, near_far, question_idx, update_idx, sham_idx, same_rejected, slot_perm_idx)` so EVERY 32-pair and 64-pair panel has exact 50/50 balance on every binary factor and near-uniform coverage of all 3 slot roles!).
     - For `split == "train"`, shuffle training presentation order independently of design-cell allocation.
   - Verify with a unit test that ANY 32-pair or 64-pair panel (including `seed=99`, `seq_len=4096` and `16384`) has exact 50/50 balance across every single binary factor AND covers all 3 revision slots (`Alpha`, `Beta`, `Gamma`)!

4. **Keep `swap_archive_payloads`, `strip_evidence_payloads`, `shift_position_ids` 100% Working**:
   - Verify `swap_archive_payloads` swaps `gold_position` and `stale_position` cleanly without touching the directive page or unrelated codes.
   - Verify `strip_evidence_payloads` masks `gold_position` and `stale_position` with `"0000"` identically across both worlds.

---

### Part 2 — Hybrid Reader, Learned Block Attention Pooling, Unified Normalized Residual Input & 3-Oracle Support (`remapkv/regime2/rope_adapter.py`)

1. **Arm Set (`ARM_NAMES`, `TRAINABLE_ARMS`)**:
   - Keep all existing arms working (`dense_frozen`, `sparse_frozen`, `attuner_qlora`, `residual_recurrent`, `gdn_residual`, `remapkv`, `oracle_evidence`) AND add the two Turn-8 Option A3 hybrid arms:
     - `remapkv_hybrid`: Static + dynamic residual readout with `BLOCK=32` mean pooling (`C2`).
     - `remapkv_hybrid_attn`: Static + dynamic residual readout with `BLOCK=32` learned intra-block attention pooling (`C3`).
   - Define `STATEFUL_QUERY_ARMS = ("remapkv", "remapkv_hybrid", "remapkv_hybrid_attn")` (all support `state_override` interventions: donor `State`, `"zero"`, or mean-state `State`!).

2. **Unified Frozen Normalized Input for Residual vs Query Controls (`Turn-8 §2.1C`)**:
   - In `_layer()`:
     - Compute `normed = layer.input_layernorm(x)` FIRST for ALL arms!
     - If `adapted and residual` (`residual_recurrent`, `gdn_residual`):
       - Compute `delta_x = self.adapters.reads[str(i)](normed, state).to(x.dtype)` (using the EXACT SAME frozen normalized input `normed` as query arms!)
       - Inject into residual stream: `x = x + delta_x`
       - Re-apply native `normed = layer.input_layernorm(x)` before `project_qkv` (preserving exact native normalization after residual injection!).
     - If `adapted and query_arm` (`attuner_qlora`, `remapkv`, `remapkv_hybrid`, `remapkv_hybrid_attn`):
       - Compute `delta = self.adapters.reads[str(i)](normed, state)` and pass to `project_qkv(attn, normed, cos, sin, delta)`.
     - Verify Step-0 difference remains EXACT `0.0` (because `out.weight` is zero-initialized!).

3. **Explicit Static + Dynamic Readout (`Turn-8 §A3`)**:
   - In `_Read`: add `hybrid: bool = False`:
     - When `hybrid=False` and `recurrent=True` (original `remapkv`, `residual_recurrent`, `gdn_residual`): keep existing pure-state formula unchanged (`sigmoid(gamma(z)) * out(from_state(norm(to_state(probe(z))) @ M^T))`).
     - When `hybrid=True` (`remapkv_hybrid`, `remapkv_hybrid_attn`): implement exact Turn-8 §A3:
       ```python
       u = self.probe(z)  # [B, T, rank] (rank=7)
       probe, _ = core.signed_norm(self.to_state(u))  # [B, T, 32]
       dyn = self.from_state(probe @ state.M.mT)       # [B, T, rank]
       gate = self.gamma(z).sigmoid()                  # [B, T, 1]
       combined = u + self.dyn_scale * gate * dyn      # exact static u + dynamic state delta!
       return self.out(combined)                       # out is zero-initialized!
       ```
       - Initialize `self.dyn_scale = nn.Parameter(torch.tensor(1.0))` (or fixed `1.0`? Make it a learnable scalar initialized to `1.0` — only `+28` params total — AND initialize `self.from_state` so `dyn` starts at comparable scale to `u` rather than `49×` smaller! Specifically `nn.init.orthogonal_` or `std = 1.0`? Better: keep clean Kaiming/standard init and normalize or scale `dyn_scale` initialized to `4.0` so `gate (0.5) * 4.0 * dyn` is `O(1)` comparable to `u` at step 1! Even cleaner: verify `||dyn_term|| / ||u||` is `~0.3–1.0` at Step 0 when `|M| ~ 1.25`!).
       - **CRITICAL**: When `state_override="zero"` ($M=0$), `dyn == 0`, so `self.out(u)` (the trained static pathway) **REMAINS INTACT**! Thus `Y_full - Y_{M=0}` isolates the true marginal causal contribution of dynamic state `M`!
       - Verify resource parity: `remapkv_hybrid` has only `+28` params over `remapkv` (`0.004%`), keeping max param / online FLOP / recurrent request FLOP deviation well inside `±8%`!

4. **Learned Intra-Block Attention Pooling (`Turn-8 §A3`, `remapkv_hybrid_attn`)**:
   - In `PrefixWriter`: add `attn_pool: bool = False`:
     - When `attn_pool=True`: add `self.pool_norm = nn.RMSNorm(hidden)` (or pure-PyTorch FP32 RMSNorm `h * torch.rsqrt(h.square().mean(-1, keepdim=True) + 1e-6)` for PyTorch 2.5.1 compatibility — `nn.RMSNorm` exists in PyTorch 2.4+ AND pure formula has zero version risk!) and `self.pool_score = nn.Linear(hidden, 1, bias=False)` (initialized to zeros so Step-0 weights are exact uniform `1/32`, identical to mean pooling at Step 0!!).
     - For each full block of `BLOCK=32` tokens (and the partial tail block if any):
       `scores = self.pool_score(rms_norm(block_h)).squeeze(-1)` -> `weights = scores.softmax(dim=-1)` -> `z_b = (weights.unsqueeze(-1) * block_h).sum(dim=-2)`!
     - Keep `PrefixWriter.forward()` returning `State(M, G)` AND add an optional `return_diagnostics: bool = False` (or helper `build_state_with_diagnostics(prefix, directive_block=None)`) returning per-block write gates `alpha` (`[B, n_blocks]`) and intermediate `M` right after `directive_block` vs final `M` at query time!
     - Check resource parity: `self.pool_score` adds only `1,536` params (`0.22%`) and `2 * 1536` FLOPs per prefix token (included faithfully in `adapter_resource_profile()` — still well inside `±8%` of `remapkv`!).

5. **Multi-Page Oracle Support in `sparse_attention()` (`Turn-8 §A2`)**:
   - Allow `oracle_pages` to be shape `(batch,)` (1 page: copy oracle) OR `(batch, num_oracle_pages)` (e.g., 4 pages: assisted oracle / composition oracle, where any negative padding entry `-1` is ignored if needed, and valid entries are in `[0, n_pages)`).
   - Deduplicate against Page-0 sink (`idx < page_size`) and `local_window` (`idx >= remote_end`) AND deduplicate any duplicate page indices inside `oracle_pages` (e.g., masking duplicates before gather or unique-masking so NO token is ever double-counted!).
   - Verify with unit tests that multi-page `oracle_pages` (`[B, 4]`) matches exact full-matrix reference to `<= 1e-5` (FP32) and `<= 1e-2` (BF16), including duplicates, page 0, and straddling local pages!

---

### Part 3 — Late-Layer Margin `L_route`, 75/25 Preservation Training, 3-Oracle Verification & Full State-Dependence Diagnostics (`remapkv/regime2/stage0a_runner.py`)

1. **Late-Layer Eligible-Remote-Only Top-K Hinge Margin Route Loss (`P0-C`)**:
   - Update `training_loss(output, answer_ids, gold_pages, teacher_logits=None, *, lambda_kl=0.0, lambda_route=0.5, route_margin=0.25, route_layers=None, eligible_remote_pages=None, top_k=4)`:
     - Select layers: default to the **final 8 adapted layers** (`sorted(output.page_scores)[-8:]`, i.e., layers `20..27` for 28L Qwen2.5, all layers for 3L tiny smoke).
     - Restrict candidate page scores strictly to **eligible remote pages** `1 .. n_remote - 1` (excluding Page-0 sink and fully-local pages! Compute `n_remote = (max(0, prefix_len - local_window) + page_size - 1) // page_size` — pass `eligible_remote_pages` cleanly from the runner!).
     - Compute exact Turn-8 hinge margin loss against the $K$-th largest competing eligible remote page (excluding `gold_page`):
       ```python
       # scores_elig: [B, L_late, G, T_ans, n_elig] (pages 1..n_remote-1)
       # gold_idx = gold_pages - 1 (shifted because page 0 is excluded!)
       # mask gold_idx with -inf to get competing scores; take k-th largest (k = min(top_k, n_elig - 1))
       # loss_route = F.relu(route_margin + kth_competing - gold_score).mean()
       ```
     - Early layers (`0..19`) receive ZERO direct `L_route` penalty, leaving them 100% free to attend to `directive_page`!
     - Keep `--lambda-route 0.0` working cleanly for answer-only ablations!

2. **75% Revision / 25% Unrelated Preservation Training Mixture (`Option A4`)**:
   - Add `--preserve-weight` (default `0.25`, matching Turn-8 `0.75 * L_revision + 0.25 * L_preserve + lambda_route * L_route` — and `--preserve-weight 0.0` disables preservation for ablations!).
   - In `_backward_world(reader, teacher, world, args, ...)`:
     - Using the **EXACT SAME prefilled `prefix`** (ZERO extra 16K prefill cost!!):
       - Compute `loss_rev` on `(world.question_ids + world.answer_ids[:-1], world.answer_ids, world.gold_page)`.
       - If `args.preserve_weight > 0`: compute `loss_pres` on `(world.unrelated_question_ids + world.unrelated_answer_ids[:-1], world.unrelated_answer_ids, world.unrelated_gold_page)`.
       - Combine `loss = (1.0 - args.preserve_weight) * loss_rev + args.preserve_weight * loss_pres` (with `L_route` already weighted inside each, or exact `0.75 * ce_rev + 0.25 * ce_pres + lambda_route * (0.75 * route_rev + 0.25 * route_pres)` — keeping exact Turn-8 scaling!).
       - Backpropagate cleanly (`(loss / args.batch_size).backward()` — note: to avoid holding two 28L autograd graphs in VRAM simultaneously, backward `(1 - w) * loss_rev / B` first, then backward `w * loss_pres / B` on the same `prefix`! That keeps peak VRAM **identical (`~4.5 GB`)**!!).

3. **3-Oracle Verification + Frozen Preservation Reference (`Turn-8 §A2 & §6.2`)**:
   - In `_verification()`: evaluate on the held-out panel:
     1. **`copy_oracle`** (`oracle_both_worlds_exact`): `oracle_pages = [world.gold_page]`
     2. **`assisted_oracle`** (`assisted_oracle_both_worlds_exact`): `oracle_pages = [world.directive_page, world.gold_page, distractor_1, distractor_2]` (4 pages)
     3. **`composition_oracle`** (`composition_oracle_both_worlds_exact`): `oracle_pages = [world.directive_page, *world.candidate_pages]` (**4 pages, IDENTICAL page set across `control` and `revision` worlds!**)
     4. **`sparse_frozen_both_worlds_exact`** & **`dense_frozen_both_worlds_exact`**
     5. **`sparse_frozen_unrelated_exact`** & **`dense_frozen_unrelated_exact`** (frozen preservation baselines on the exact same held-out pairs!)
     6. **`stripped_exact`** (`<= 0.01`)
   - Note: reuse the SAME `prefill_pair` cache across all readers so 3-oracle verification stays super fast (`< 4 min` for 64 pairs at 4K)!

4. **Full Turn-8 §3.2 State-Dependence Diagnostics (`_evaluate`)**:
   - For all `STATEFUL_QUERY_ARMS` (`remapkv`, `remapkv_hybrid`, `remapkv_hybrid_attn`), record all of Turn-8 §3.2's mandatory diagnostics in every evaluation report:
     1. **State geometry**:
        - `mean_M_frob`, `within_pair_delta_M_frob` ($\|M_C - M_R\|_F$), `within_pair_delta_M_rel` ($\|M_C - M_R\|_F / \|M\|_F$), `cross_history_delta_M_frob` ($\|M_i - M_{i+1}\|_F$ across consecutive pairs).
        - `delta_M_after_directive_frob` vs `delta_M_at_query_frob` (exact retention ratio across intervening filler!).
        - `writer_admission_mean_directive`, `writer_admission_mean_archive`, `writer_admission_mean_filler` (mean write gate $\alpha_t$ per region!).
        - `projected_delta_q_diff_frob` ($\|\Delta q^{C-R}\|_F$ at fixed host input $x$, averaged over adapted layers!).
     2. **Full intervention suite (with exact prediction-level flip counts!)**:
        - `zero_both_worlds_exact` & `dynamic_state_benefit` ($D_{\rm dyn} = Y_{\rm full} - Y_{M=0}$)
        - `shuffled_both_worlds_exact` & `counterfactual_shuffle_cost` ($D_{\rm cf} = Y_{\rm full} - Y_{\rm paired\_swap}$, aliased to `state_shuffle_delta` for continuity)
        - `mean_state_both_worlds_exact` ($M_i \leftarrow \bar{M}_{\text{eval}}$, where $\bar{M}$ is computed as the mean state across the evaluation panel — or even better, mean state computed over a fixed disjoint 32-pair sample from the training panel $\bar{M}_{\text{train}}$!) & `mean_state_delta` ($Y_{\rm full} - Y_{\bar{M}}$)
        - `cross_donor_both_worlds_exact` ($M_i \leftarrow M_{(i+1) \bmod N}$, cross-history donor!)
        - **Exact world-level flip diagnostics under paired state swap**:
          - `paired_swap_pred_flip_rate` (fraction of individual worlds whose greedy 4-token prediction ACTUALLY changed under `state_override = states[1-side]`!)
          - `paired_swap_donor_redirect_rate` (fraction of worlds where swapped prediction became `world.stale_ids`, i.e., donor's answer!)
          - `paired_swap_pairs_lost` & `paired_swap_pairs_gained` (proving zero hidden cancellation!).
     3. **Keep `swapped_payload_paired_exact`, `evidence_removed_exact`, `position_shift_delta`, `by_distance`, `by_position`, `trained_eval_prefix_kv_immutable`, `trained_eval_prefix_kv_checks` intact!**

5. **Strengthened Preservation & State-Use Gates (`Turn-8 §6.2 & §6.3`)**:
   - Update `evaluate_stage0a_gate()` (keeping fail-closed P0/P1/P2 rigor from v4.1 intact!):
     - Enforce 3-part preservation gate on `min(unrelated_control_exact, unrelated_revision_exact) >= 0.90`, `abs(unrelated_control_exact - unrelated_revision_exact) <= 0.02`, AND `sparse_frozen_unrelated_exact - min(unrelated_control_exact, unrelated_revision_exact) <= 0.02` (when `sparse_frozen_unrelated_exact` is present).
     - Enforce state-use gate independently of competitor ranking (`dynamic_state_benefit >= 0.05`, `counterfactual_shuffle_cost >= 0.05`, `counterfactual_shuffle_cost >= 0.5 * dynamic_state_benefit`, `paired_swap_pred_flip_rate >= 0.15` for pilot!).
     - Support `--screen-mode` or `--arm` accepting any of `attuner_qlora`, `remapkv`, `remapkv_hybrid`, `remapkv_hybrid_attn`, `residual_recurrent`, `gdn_residual` cleanly!

---

## Verification Requirements (MUST RUN AND REPORT EXACT NUMBERS)
1. Run full `remapkv` CUDA pytest suite (`pytest -q remapkv/tests/test_regime2_stage0.py` and `pytest -q remapkv/tests/`).
2. Verify ALL anti-shortcut heuristics across 256 pairs on `train`, `dev`, `test` at 4K and 16K — **EXPLICITLY INCLUDING**:
   - Every confirmed & rejected template has **identical word count** (`abs(words - c)` = **50%** for ALL `c`!),
   - Colon offset, shorter/longer by chars/words/Qwen tokens, first/last/target-last, single-world frequency, paired frequency, archive position, optimal 27-mapping inversion, AND slot-role symmetry (`Alpha/Beta/Gamma` each ~33% in control & revision!).
3. Verify balanced 32-pair and 64-pair panels (`seed=99`, 4K & 16K) have exact 50/50 factor balance and all 3 revision slots represented!
4. Verify multi-page `oracle_pages`, late-layer eligible-remote margin `L_route`, `remapkv_hybrid` & `remapkv_hybrid_attn` Step-0 diff `0.0` + resource parity + `M=0` preserves static path `out(u)`, unified `input_layernorm` residual input, and `16K BF16` 28-layer training peak VRAM `< 6.5 GB` with `preserve_weight = 0.25`.
5. Verify `sha256sum remapkv/phase2_benchmark.py` == `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`, `remapkv/core.py` untouched, and `git diff --name-only` lists ONLY the 4 whitelisted files.
6. Do NOT commit or push; report all exact metrics concisely in English.
