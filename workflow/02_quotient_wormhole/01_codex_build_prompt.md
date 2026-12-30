# Codex Build Harness: `d=0` Quotient-Space Poincaré Wormhole Pilot (`exp/quotient-wormhole`)

Please respond strictly in **English**.

## Mission
Implement two clean, strictly causal, mathematically exact **quotient-space Poincaré wormhole** arms built directly on top of the verified `m4_vanilla` (`PoincareHierarchy`) backbone and `_Directory` balanced 4-ary tree, to test whether true `d_~ = 0` equivalence-class gluing (zero toll, zero Möbius warp, zero boilerplate contamination) improves over standalone `m4_vanilla` on `R3` (`top_pages=4`), `R4` (`top_pages=1`), and `R6-v4 opt1` (`kvbind_hier`, frozen Qwen2.5-1.5B-Instruct).

## Hard File Whitelist & Frozen Boundaries
**ONLY create or edit these 6 files inside this worktree** (`/home/erzhu419/mine_code/MEIS/.meis_v3_quotient_wt`):
1. `hegelkv/quotient/__init__.py` (NEW)
2. `hegelkv/quotient/equivalence.py` (NEW)
3. `hegelkv/quotient/m4_quotient.py` (NEW)
4. `hegelkv/tests/test_quotient_wormhole.py` (NEW)
5. `hegelkv/train_eval.py` (minimal additive arm wiring + automatic post-eval `quotient_off` causal readout)
6. `hegelkv/r6_qwen_adapter.py` (minimal additive arm wiring + automatic post-eval `quotient_off` causal readout)

**DO NOT touch** `remapkv/`, `hegelkv/interface.py`, `hegelkv/__init__.py`, `hegelkv/modules/`, `hegelkv/executor.py`, or any other file. All frozen boundaries must remain **0 diff** vs `6f627e5`.

## Exact Mathematical & Engineering Specification

### 1. Strictly Causal, Level-Mean-Centered `O(U * K)` Equivalence Partition (`hegelkv/quotient/equivalence.py`)
Design an `EquivalencePartitioner(nn.Module)` that operates strictly on visible/complete tree nodes **at each tree level `ell`** (excluding the root level):
- **Inputs**: `bank: NodeBank`, `levels: list[tuple[...]]` (the exact level slices produced by `_Directory.index`, where each level tuple contains `(ids, span, child, key, summary, radius)`).
  - Never inspect future/invisible/incomplete pages (`ids < 0`), private bytes, or labels.
  - Strictly causal: compute everything per-row (each batch row `b` is one `(sequence, cut)` snapshot).
- **Anti-Boilerplate Level-Mean Centering**:
  - For each level `ell` with `>= 2` valid nodes (excluding the root level), compute the mean of `key` over valid nodes (`ids >= 0`) in that row and level.
  - Subtract it: `centered = key - level_mean`.
  - Mark node `u` as eligible iff `valid_u` AND `centered_norm_u > 1e-3`. Identical filler/boilerplate pages have `centered_norm == 0` and are excluded so they cannot pollute equivalence classes!
- **Learnable Equivalence Embedding**:
  - `self.equiv_proj = nn.Linear(d, d, bias=False)` initialized to exact identity `I_d`.
  - `e_u = F.normalize(self.equiv_proj(centered_u), dim=-1, eps=1e-4)` (masked to 0 when ineligible).
- **Bounded `O(U * K)` Candidate Probing (ZERO dense `U x U` matrix!)**:
  - Mirror `hegelkv/modules/m2_hegel.py` LSH bucketing style, restricted per tree level:
    - Fixed deterministic buffer `planes: [d, 4]` (4 bits = 16 buckets), seeded locally so init is reproducible without consuming global RNG.
    - Also a fixed deterministic buffer `rank_weights: [d]` for continuous intra-bucket sorting.
    - Hash eligible nodes into bucket `0..15` (ineligible -> sentinel bucket `16`), sort by continuous signature within each bucket, and probe a centered window of `K = 8` same-level eligible peers per node (skipping self, strictly inside the same level; never crossing levels and never allocating `[N, U, U]`).
- **True Equivalence-Relation Partition**:
  - Compute cosine similarity `s_uv = (e_u * e_v).sum(-1)` over the bounded window `K = 8` (masked to `-inf` for invalid/ineligible slots).
  - Threshold: learnable `self.raw_tau = nn.Parameter(...)` such that `tau = 0.25 + 0.70 * torch.sigmoid(self.raw_tau)`. Allow constructor kwarg `init_tau: float = 0.55` (initialize `raw_tau` via inverse sigmoid so `tau == init_tau` at step 0, clamping `init_tau` into `(0.26, 0.94)`).
  - Differentiable equivalence weight: `w_uv = torch.sigmoid(gamma * (s_uv - tau))` with `gamma = 8.0`.
  - **Mutual top-`D` symmetry** (`D = min(cfg.degree, 2)`, at least 1): an edge `(u, v)` is a mutual candidate iff `v` is in `u`'s top-`D` valid peers within the `K=8` window, `u` is in `v`'s top-`D` valid peers within `v`'s `K=8` window, AND `s_uv > tau` (use detached `s_uv` / `tau` only for discrete topology selection, keeping `w_uv` differentiable!).
  - **Disjoint Equivalence Classes of Size `<= D + 1` (max 3 nodes)**:
    - Run a fast deterministic 1-pass greedy partition (no Python loop over `U` if easy, or clean vectorized / bounded-batch PyTorch) so that:
      - If `u` and `v` are placed in the same class `C`, EVERY node in `C` is equivalent to every other node in `C` (reflexive, symmetric, transitive!).
      - Every class has size `<= D + 1` (`<= 3`).
      - No node appears in more than one class (disjoint!).
      - Cross-level pairs are impossible.
      - Store up to `M = D` (max 2) peer indices per node: `peer_ids [N, U, M]`, `peer_valid [N, U, M]` (bool), `peer_weight [N, U, M]` (float in `[0, 1]`, recomputed differentiably from `<e_u, e_v>` and `tau` so gradients flow into `equiv_proj` and `raw_tau`!).
      - Sort each node's valid peers deterministically (e.g. descending similarity, tie-break by node index).
  - **Two Runtime Ablation Switches** (toggleable at eval without altering weights!):
    - `self.quotient_off: bool = False`: when `True`, returns all `peer_valid = False`, `peer_ids = -1`, `peer_weight = 0.0` (so the model reduces **bit-for-bit identically** to `m4_vanilla`).
    - `self.sham_quotient: bool = False`: when `True` (and `not self.quotient_off`), keeps the exact same count of active nodes / valid peer slots per row and level, but replaces each valid peer with a deterministic cyclic permutation among valid non-self same-level nodes (forming a width-matched anti-cheating control; ensure `sham_quotient` never creates self-loops; if a level has only 1 eligible node, leave it inactive; if a level has only 2 eligible nodes, pick another valid same-level node or keep deterministic non-self shift). Also recompute `peer_weight` differentiably for the sham pairs so gradients flow identically if trained with `sham_quotient=True`.
    - Provide `set_quotient_off(flag: bool)` and `set_sham_quotient(flag: bool)` methods (and expose them on `QuotientDirectory`).
  - **Diagnostic**: Store `self.last_active_rate: float` = fraction of eligible nodes placed into classes of size `>= 2` (averaged over the last `index()` call; compute strictly under `no_grad`/detached floats). Note: on `eval`, track running or last-call value so `train_eval.py` and `r6_qwen_adapter.py` can report mean `quotient_active_rate` across eval batches. Also expose `last_num_classes` / `last_mean_class_size` if convenient.

**Important Subtlety on `equiv_proj` Gradient & Cold Start**:
- When a glued pair `(u, v)` is formed because `s_uv > tau`, `w_uv = sigmoid(8 * (s_uv - tau))` is `> 0.5` (and approaches `1.0` as `s_uv` rises or `tau` falls).
- Using `log_w = torch.log(w_uv.clamp_min(1e-6))` gives smooth negative penalty near the boundary and approaches **exact 0.0 (zero toll)** as `w_uv -> 1.0`.
- Remember: in `index()`, if `bank.key` is detached? No! Do NOT detach `bank.key` or `equiv_proj` when computing `peer_weight`, so `route_loss` backpropagates through `peer_weight` into `equiv_proj`, `raw_tau`, AND `topology.key`!

### 2. Shared Geometry (`PoincareQuotientGeometry` in `hegelkv/quotient/m4_quotient.py`)
Must subclass (or faithfully wrap all parameters of) `hegelkv.modules.m4_vanilla.PoincareHierarchy` so that:
- All `m4_vanilla` components are **100% intact**: `raw_c`, `raw_temp`, `content_scale`, `query_radius`, `feature_radius`, `query_channels`, `log_base`, `raw_steps`, `centers`, `raw_widths`, `_tangent`, `expmap0`, `poincare_distance`, `_mix`, and the exact `1e-3 * (c.log().square() + temp.log().square() + q_penalty + f_penalty)` `aux` loss!
- **Exact Bias-Free `d_~ = 0` Quotient Pseudometric**:
  Inside `score(self, q: Tensor, slate: Slate)`:
  1. Run with `torch.autocast(device_type=q.device.type, enabled=False)` in FP32, identically to `PoincareHierarchy.score`.
  2. Compute `s_base`, `tq`, `aux` identically to `PoincareHierarchy.score` (same `vq`, `vf`, `x`, `y`, `dist_sq`, `content`, `tq = q.unsqueeze(1) + self._mix(vq, rf)`).
     - **ZERO Möbius warp** on `tq`! Never touch `log_a`/`exp_b`.
  3. Check `params = slate.edge_params`:
     - If `"quotient_peer_features"` is in `params` AND `"quotient_peer_valid"` is in `params` AND `"quotient_peer_weight"` is in `params`:
       - `pf = params["quotient_peer_features"].float()` shape `[A, C, M, d]`
       - `pv = params["quotient_peer_valid"].bool()` shape `[A, C, M]`
       - `pw = params["quotient_peer_weight"].float()` shape `[A, C, M]`
       - Fast path: if `bool(pv.any())`:
         - Score every peer feature with the **EXACT same `PoincareHierarchy` scorer**:
           `vf_p = self._tangent(pf, self.feature_radius)`
           `y_p = expmap0(vf_p, c)`
           `dist_sq_p = 4.0 * (x.unsqueeze(2) - y_p).square().sum(-1)` if `self.euclidean_limit` else `poincare_distance(x.unsqueeze(2), y_p, c).square()`
           `content_p = (vq.unsqueeze(1).unsqueeze(2) * vf_p).sum(-1)`
           `s_peer = -dist_sq_p / temp + self.content_scale.float() * content_p`
         - Add `log_w = torch.log(pw.clamp_min(1e-6))`, mask invalid peers to `-torch.inf`:
           `best_peer = (s_peer + log_w).masked_fill(~pv, -torch.inf).amax(dim=-1)`
         - Combine with **ZERO `+log 2` inflation bias**:
           `has_peer = pv.any(dim=-1)`
           `s_quot = torch.where(has_peer, torch.maximum(s_base, best_peer), s_base)`
           *(Note: avoid NaN gradients when `has_peer` is False! Mask `best_peer` with `torch.where(has_peer, best_peer, s_base)` cleanly and ensure `pf` only feeds active positions or safe finite values so backward never produces `inf * 0 = NaN`!)*
         - Record detached diagnostic `self.last_override_rate = float(((s_quot > s_base + 1e-6) & slate.valid & has_peer).sum().item() / max(int(slate.valid.sum().item()), 1))`
       - Else: `s_quot = s_base`, `self.last_override_rate = 0.0`
     - Else: `s_quot = s_base`, `self.last_override_rate = 0.0`
     - If `"glued_slot_valid"` is in `params` AND `"glued_slot_weight"` is in `params`:
       - `gv = params["glued_slot_valid"].bool()` shape `[A, C]`
       - `gw = params["glued_slot_weight"].float()` shape `[A, C]`
       - `s_quot = torch.where(gv, s_quot + torch.log(gw.clamp_min(1e-6)), s_quot)`
       *(Note: verify `gv` is False on slot 0 prepended by `executor.py` when `top_pages > 1` because `prepend` uses `value=0` which becomes `False` / `0.0`!)*
     - **Near-Zero Guard Penalty for Portal Edges**:
       - `is_edge = slate.kinds == Kind.EDGE`
       - `guard = torch.where(is_edge, s_quot.new_full(s_quot.shape, 12.0), torch.zeros_like(s_quot))`
       - *(Since `F.logsigmoid(12.0) ≈ -6.1e-6`, portal edges pay essentially zero toll!)*
     - Return `(s_quot, tq, guard, aux)`.
  4. **Bit-for-bit Reduction Requirement**: When `quotient_off=True` (so `pv` is all `False` and `gv` is all `False`, and `is_edge` is all `False`), `PoincareQuotientGeometry.score` must produce the **exact same scores, `tq`, `guard`, and `aux`** as `PoincareHierarchy.score` (within `< 1e-5`).

### 3. Shared Directory (`QuotientDirectory(_Directory)` in `hegelkv/quotient/m4_quotient.py`)
Subclass `_Directory` from `hegelkv.executor` so that:
- Balanced 4-ary node IDs match `_Directory` **identically** (so `train_eval._candidate_spans` and `executor.prepare_direct_frozen_space()` work automatically without modifying `executor.py`!).
- Preserve `self.key`, `self.normalize_interior_keys`, `self.cfg`, `self.flat`, `self.lateral` compatibility.
  - Note: For `mode="glued"`, set `self.lateral = False` and return `edges = None` from `index()` (100% apples-to-apples with `m4_vanilla`, guaranteed `hops = 0`, `t_cyc = 0`).
  - For `mode="portal"`, set `self.lateral = True` (provided `cfg.degree > 0`) and return an `EdgeBank` from `index()` with `err_eps = 0.0`, `lip_L = 1.0`, and `edge_bias = 0.0` (NO learnable negative `-0.75` bias, NO toll!).
- Note carefully: In `HegelKVExecutor.__init__`, check lines 873–889 of `hegelkv/executor.py`:
  When `topology` is passed explicitly, `HegelKVExecutor` does `if getattr(self.topology, "lateral", False): self.address.weight.copy_(self.context.weight)` (and leaves `topology.key` alone unless `isinstance(self.topology, _Directory)` — since `QuotientDirectory` subclasses `_Directory`, `self.topology.key.weight.copy_(eye)` runs cleanly!). That's nice and clean!
  Also check `executor.py:2166`: `prepare_direct_frozen_space()` checks `if isinstance(self.topology, _Directory):` and sets `self.topology.normalize_interior_keys = True` and `nn.init.eye_(self.topology.key.weight)`. Because `QuotientDirectory` subclasses `_Directory`, this works automatically for R6!
- Build tree levels identically to `_Directory.index`, capturing `levels` (and recording each node's level index `node_level [U]`, leaf mask, and root level). Then run `self.partitioner(bank, levels)` to obtain `peer_ids [N, U, M]`, `peer_valid [N, U, M]`, `peer_weight [N, U, M]`.
- Store them on a `_QuotientNodeBank(NodeBank)` dataclass subclass with fields `(peer_ids, peer_valid, peer_weight, node_level)`.
- Implement helper methods on `QuotientDirectory`: `set_quotient_off(flag: bool)`, `set_sham_quotient(flag: bool)`, `quotient_active_rate() -> float`, `quotient_override_stats() -> dict`.

**`mode="glued"` (`m4_quotient_glued`) `propose()` logic**:
- Standard `fanout = cfg.fanout` (4) vertical children slots `[0..F-1]`, identical to `_Directory.propose`.
- **Plus `fanout = 4` glued slots `[F..2F-1]`** from the equivalence partition:
  - **Frontier Deduplication Guard (CRITICAL for `top_pages=1` on R4 & R6!)**:
    - For each query frontier row `a` (`row_a, node_a`), collect the active frontier nodes sharing the same `row_a` (`frontier_same_row`). Notice `frontier` is packed per `(seq, query)` index `row`, so two frontier entries belong to the same query iff `row[a] == row[b]`!
    - If a candidate partner `v*` is ALREADY in the same query row's active `frontier`, mask out all glued slots coming from `v*` (`glued_valid = False`).
  - Case A (`node` is at interior level `>= 2`, i.e. its children are non-leaves):
    - Take `node`'s strongest mutual equivalence partner `v* = peer_ids[row, node, 0]` (if `peer_valid[row, node, 0]` is True and `v*` is not in the same query's active frontier).
    - Expose `v*`'s `fanout=4` children (`Kind.CHILD`, skipping `-1`), with `glued_slot_valid = True` and `glued_slot_weight = peer_weight[row, node, 0]`.
  - Case B (`node` is at level `1`, i.e. its children are leaves):
    - If `node` has a valid level-1 mutual partner `v*` (not in same query's active frontier): expose `v*`'s `fanout=4` leaves (`Kind.LEAF`), with `glued_slot_valid = True`, `glued_slot_weight = peer_weight[row, node, 0]`.
    - Else (no level-1 partner): for each of `node`'s `fanout=4` own leaves `l_i` (`i = 0..F-1`), if `l_i >= 0` has a valid leaf-level mutual partner `l_i* = peer_ids[row, l_i, 0]`, expose `l_i*` as glued leaf slot `F + i` (`Kind.LEAF`, **deduplicated against `node`'s own 4 leaves** and against already-chosen glued leaves in the same row), with `glued_slot_valid = True`, `glued_slot_weight = peer_weight[row, l_i, 0]`.
  - Case C (singleton root or leaf node with no children): glued slots are padded (`id=-1, valid=False, Kind.PAD`).
- **Wait — `quotient_off` bit-for-bit check**: When `self.partitioner.quotient_off` is `True`, all `F` glued slots have `valid=False, Kind.PAD, id=-1`, and all `quotient_peer_valid` are `False`, and all `glued_slot_valid` are `False`.
  - Check: does `executor.py` give bit-for-bit identical routing/scores/softmax when extra `valid=False` PAD slots exist?
    - Check `_masked_softmax`: masked to `finfo.min`, softmax weight is 0!
    - Check `aux` loss in `PoincareHierarchy`: `f_penalty = ((rf - 1.0).square() * slate.valid).sum() / slate.valid.sum().clamp_min(1)` — ignores `valid=False` slots!
    - Check `executor.py:1347`: `scores.masked_fill(~valid, 0)`.
    - So yes, scores, `tq`, `aux`, chosen IDs, and logits match `m4_vanilla` up to `< 1e-5` (and even cleaner, we can verify with a unit test).
- **Check `quotient_peer_*` attachment on ALL slots `[0..2F-1]`**:
  - For every valid candidate slot `c` targeting node `u_c` (`u_c = ids[a, c]`), attach:
    - `quotient_peer_ids` -> lookup `bank.peer_ids[row, u_c]` (`[A, C, M]`)
    - `quotient_peer_features` -> `bank.key[row, peer_ids]` (`[A, C, M, d]`, zero-filled where invalid)
    - `quotient_peer_valid` -> `bank.peer_valid[row, u_c]` (`[A, C, M]`, bool, default `False`!)
    - `quotient_peer_weight` -> `bank.peer_weight[row, u_c]` (`[A, C, M]`, float, default `0.0`!)
  - For `glued_slot_valid` (`[A, C]`, bool, default `False`) and `glued_slot_weight` (`[A, C]`, float, default `0.0`): True only on valid glued slots `[F..2F-1]`.
  - **CRITICAL `prepend` safety check (`executor.py:1265`)**: On `top_pages > 1` (`R3`), `executor.py` prepends a slot with `value=0` to every tensor in `slate.edge_params`! Because `quotient_peer_valid` is `bool` (0 -> `False`), `quotient_peer_weight` is `float` (0 -> `0.0`), `glued_slot_valid` is `bool` (0 -> `False`), and `glued_slot_weight` is `float` (0 -> `0.0`), prepended slot 0 is 100% safe!
  - Also check `executor.py` `pack()`: `pack(v)` uses `fill=0` for all `edge_params` — again `0` means `False`/`0.0`, 100% safe!
  - Note: For `glued_slot_weight` on a glued slot from partner `v*`, we do NOT want `log(pw)` applied twice (once via `quotient_peer` and once via `glued_slot`). Only `quotient_peer` applies to non-glued slots' peers (or peers of `u_c` itself), while `glued_slot_weight` applies the edge confidence from `node -> v*`. Keep them cleanly separated!
  - Check `_route_loss` candidate spans on `m4_quotient_glued`: because glued slots carry real balanced 4-ary `_Directory` IDs (`Kind.CHILD` or `Kind.LEAF`), `train_eval._candidate_spans` decodes their exact token intervals automatically!
  - Check **important subtlety on `leaf` IDs**: For `Kind.LEAF`, `executor.py` expects `slate.ids` to be the local node index (for `bank.ids`, leaf indices equal physical page ordinals `0..P-1` in `_Directory`), and `_Directory.propose` sets `ids = bank.children[row, node]`. Same for glued leaves: `v*`'s children are physical leaf indices `0..P-1`! Verify `bank.span` and `bank.ids` align!

**`mode="portal"` (`m4_quotient_portal`) `propose()` logic**:
- Returns an `EdgeBank` from `index()` with `endpoints [N, U, D, 2]` (where `donor = peer_ids`, `recipient = u`), `live = peer_valid`, `version = peer_valid.long()`, and `params = dict(err_eps=0.0, lip_L=1.0, peer_weight=peer_weight, peer_valid=peer_valid)`.
- In `propose()`, emit standard `F=4` children slots + `D` (at most `cfg.degree`, i.e. 2) `Kind.EDGE` portal slots from `edges`:
  - Mask any portal whose `donor` is already in the same query row's active `frontier` (`valid = False`).
  - Set `score_bias = 0.0` (NO `-0.75` edge bias!).
  - Set `err_eps = 0.0`, `lip_L = 1.0`, `err = 0.0`, `is_edge = (kinds == Kind.EDGE) & valid`.
  - Set `glued_slot_valid = is_edge`, `glued_slot_weight = peer_weight` (so `equiv_proj` & `raw_tau` get smooth gradients via `log(w)`!).
  - Set `quotient_peer_features`, `quotient_peer_valid`, `quotient_peer_weight` on all valid slots using `bank.peer_*` (safe 0/False defaults!).
  - **WAIT — check `executor.py` line 1338–1345 & line 1429+**:
    - On `Kind.EDGE`, `executor.py:1345` adds `F.logsigmoid(guard.clamp(-12, 12))` — since `PoincareQuotientGeometry` returns `guard = 12.0` on `is_edge`, this adds `-6.1e-6 ≈ 0.0`!
    - On `Kind.EDGE`, `executor.py:1430` marks `visited = torch.cat((visited, node))` and `cycle = (target == visited).any(-1)`, preventing any revisit cycles; `exhausted = hops >= cfg.max_hops`.
    - Because `m4_quotient_portal` uses `Kind.EDGE` with `edges != None`, `executor.py` automatically logs `hop_rate`, `trunc_cycle`, `trunc_hops`, AND runs `compute_physical_edge_drop` on `R3`!
    - **Check `quotient_off` with `mode="portal"`**: When `self.partitioner.quotient_off` is True, `edges.live` is all `False`, so `propose()` emits zero live `Kind.EDGE` slots and zero `quotient_peer_valid`, reducing bit-for-bit to `m4_vanilla`!

### 4. Minimal Wiring in `hegelkv/train_eval.py` and `hegelkv/r6_qwen_adapter.py`
- **`hegelkv/train_eval.py`**:
  - Add `"m4_quotient_glued"` and `"m4_quotient_portal"` to `ARMS`.
  - In `build_arm()`: route `"m4_quotient_glued"` and `"m4_quotient_portal"` to `build_quotient_arm(arm, cfg, flags, use_reopen=..., use_address_sketch=..., stop_cost=..., uniform_page_pool=...)` in `hegelkv.quotient.m4_quotient`.
  - In `_evaluate()` (or after the final `publish()` pass, ONLY when `not provisional` and `hasattr(model.topology, "set_quotient_off")` and `not args.ablation_flags.get("quotient_off", False)`):
    - Inside a `try ... finally: model.topology.set_quotient_off(False)` block:
      - First record `quotient_active_rate` (and `quotient_override_rate` if present) collected during the main final eval pass!
      - Run one clean eval pass over `args.eval_lens` × `regimes` with `model.topology.set_quotient_off(True)` (skipping `interchange_pairs` / `pending_swaps` to stay fast!).
      - Attach into `results[str(length)][regime]`:
        - `"quotient_active_rate"`: mean active rate observed in normal eval (from `index()` hook counter or direct attribute reset/accumulate in `_Evaluation`)
        - `"quotient_override_rate"`: mean override rate observed in normal eval
        - `"quotient_off_accuracy"`: accuracy with `quotient_off=True`
        - `"quotient_drop"`: `accuracy - quotient_off_accuracy`
      - Also reset/restore `model.topology.set_quotient_off(False)` cleanly in `finally:`.
- **`hegelkv/r6_qwen_adapter.py`**:
  - Add `"m4_quotient_glued"` and `"m4_quotient_portal"` to `--arm` CLI choices and handle them in `_r6_arm()`.
  - Keep `load_r6_checkpoint` compatible with the new arms (`_r6_arm` handles both).
  - In `_run()`, when `hasattr(model.topology, "set_quotient_off")` and `not flags.get("quotient_off", False)`:
    - Track mean `quotient_active_rate` and `quotient_override_rate` during `_evaluate()` (inside `_evaluate`, reset/collect counters if `hasattr(model.topology, "reset_quotient_stats")`).
    - For each length in `args.eval_lens`, inside `try ... finally: model.topology.set_quotient_off(False)`, run `_evaluate` once with `set_quotient_off(True)` and add `"quotient_active_rate"`, `"quotient_override_rate"`, `"quotient_off_paired_route_acc"`, and `"quotient_drop"` (`paired_route_acc - quotient_off_paired_route_acc`) to `results[str(length)]`.
    - **Make sure existing arms (`b0_flat`, `b1_symtree`, `m4_vanilla`, `m4_hegel`, `m4_hegel_eucl`, `m2_hegel`, etc.) are 100% unchanged!**

### 5. Comprehensive Unit Tests (`hegelkv/tests/test_quotient_wormhole.py`)
Write focused, fast tests covering BOTH CPU and CUDA (`@pytest.mark.skipif(not torch.cuda.is_available(), ...)`):
1. **Exact `m4_vanilla` reduction**: copy identical `PoincareHierarchy` & `_Directory` weights into `m4_quotient_glued` and `m4_quotient_portal` with `quotient_off=True`, assert forward logits and scores match `m4_vanilla` within `1e-5` (and on R6 `forward_preencoded` too!).
2. **Strict causality**: mutate tokens at `pos >= cut` (in both R3 and R4 batches, and `frozen.writer` / `neutral_address` at `pos >= cut` in R6 synthetic batches), assert `0.0` diff in `peer_ids`, `peer_valid`, `peer_weight`, and model outputs.
3. **Equivalence-relation axioms**: verify reflexivity/symmetry/disjointness/transitivity within classes, class size `<= D + 1 = 3`, cross-level edges == 0, boilerplate-centering excludes identical filler pages (`centered_norm == 0` -> never glued), and zero cycles (`trunc_cycle == 0`) on R3/R4 synthetic batches.
4. **Exact `d_~ = 0` pseudometric & zero `+log 2` bias**: craft a `Slate` with `peer_weight = 1.0`, verify:
   - `s_quot(q, u) == s_quot(q, v)` when `u` and `v` are mutual peers (`d_~(u, v) = 0`)!
   - When `s_base(q, u) == s_base(q, v)` and `w=1`, `s_quot == s_base` (NO `+log 2` inflation bias!).
   - Verify `tq` matches `m4_vanilla`'s `tq` identically (zero Möbius distortion).
   - Verify portal edge `guard == 12.0` (`logsigmoid(12) > -1e-4`).
5. **Gradient flow & `prepend`/frontier-dedup safety**:
   - `R3` (`top_pages=4`): backward pass reaches `equiv_proj.weight`, `raw_tau`, and `PoincareHierarchy` params with finite nonzero grads; verify `prepend` slot 0 keeps `quotient_peer_valid == False` and `glued_slot_valid == False`.
   - `R4` (`top_pages=1`): verify frontier dedup masks out any partner already in the same query's frontier; backward pass finite and nonzero.
   - `R6` (`forward_preencoded` + `prepare_direct_frozen_space()`): works cleanly with both `m4_quotient_glued` and `m4_quotient_portal`, backward pass finite and nonzero.
6. **`sham_quotient=True` control**: preserves active rate / valid peer count per row & level while permuting partners with zero self-loops.
7. **CUDA AMP smoke**: FP16 (R3/R4) and BF16 (R6 synthetic) forward + backward produce zero NaNs/Infs and valid `quotient_off` eval restoration (`model.topology.partitioner.quotient_off` is `False` afterward).
8. **No dense `U x U` allocation**: verify `equivalence.py` uses bounded `K=8` probing and does not construct an `[N, U, U]` tensor (check source/shape in test with `U=256`).

## Verification Before Finishing
Run inside `/home/erzhu419/mine_code/MEIS/.meis_v3_quotient_wt`:
- `python3 -m py_compile hegelkv/quotient/__init__.py hegelkv/quotient/equivalence.py hegelkv/quotient/m4_quotient.py hegelkv/train_eval.py hegelkv/r6_qwen_adapter.py hegelkv/tests/test_quotient_wormhole.py`
- `git diff 6f627e5 -- remapkv/ hegelkv/interface.py hegelkv/__init__.py hegelkv/modules/ hegelkv/executor.py` (MUST be empty / 0 diff!)
- `git status --short` (confirm ONLY the 6 whitelisted files + this workflow prompt file are modified/created).
- Do NOT run heavy GPU training or local CPU pytest suites — we will run CUDA pytest on `jtl311linux` immediately after your build.
- Return a concise summary of what you built, any subtle design choices, and exact diff stats.
