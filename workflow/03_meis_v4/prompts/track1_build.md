# Neon Surgical Harness Prompt — MEIS v4 Track 1 (`M2-RC5` + `o_inner` Macro Sufficiency + Pure Quotient Portals)

You are implementing **MEIS v4 Track 1** on branch `v4/track1-asym-portal` inside the isolated git worktree `/home/erzhu419/mine_code/MEIS/.meis_v4_wt_t1`.
Respond strictly in **English**. Write clean, minimal, well-typed PyTorch code with concise English comments/docstrings.

## Hard File Whitelist & Frozen Boundaries
- **ONLY create/edit these 3 files**:
  1. `hegelkv/v4/track1_asym_portal.py`
  2. `hegelkv/v4/run_track1.py`
  3. `hegelkv/tests/test_v4_track1.py`
- **NEVER modify ANY other file** (especially `remapkv/`, `paper*/`, `phase*/`, `hegelkv/interface.py`, `hegelkv/__init__.py`, `hegelkv/modules/`, `hegelkv/quotient/`, `hegelkv/sota_bench/`, `hegelkv/executor.py`, `hegelkv/train_eval.py`, `hegelkv/r6_qwen_adapter.py`). Subclass or wrap frozen v3 classes cleanly inside `track1_asym_portal.py`.

## First: Inspect Existing Frozen Code (Read-Only)
Before coding, inspect:
- `hegelkv/modules/m2_hegel.py` (especially `_Level`, `_merge`, `_tree`, `propose`, `index`, `revise`, `_NORM_FLOOR`)
- `hegelkv/quotient/equivalence.py` (`EquivalencePartitioner`) and `hegelkv/quotient/m4_quotient.py` (`QuotientDirectory`, `PoincareQuotientGeometry`)
- `hegelkv/executor.py` (`HegelKVExecutor`, `_read` around `STOP`, `Kind.STOP`, `available`, `self.public`, `self.stop_cost`, `_prefill`, `_gather`)
- `hegelkv/train_eval.py` (`_parse_args`, `_train`, `_evaluate`, `_candidate_spans`, `compute_total_loss`, `build_arm`)
- `hegelkv/r6_qwen_adapter.py` (how `KVBindHierEngine` / `m2_hegel` runs in `r6_v4` with `--route-warmup-steps 150`)
- `hegelkv/tests/test_w5_early_stop.py` and `hegelkv/tests/test_quotient_wormhole.py` (conventions)

## What To Build

### 1. `hegelkv/v4/track1_asym_portal.py`
Build a clean, modular implementation of the **unified asymmetric tree + macro sufficiency early-stop + pure physical quotient portals**:

1. **`AsymPortalTree(HegelWormholeTree)`**:
   - **RC5 Fix (`fix_rc5: bool = True` toggle for exact paired ablation)**:
     - In frozen `m2_hegel.py`, `_merge(semantic=False)` averages unnormalized `routes` (`route = (child_weights[..., None] * routes).sum(2)`) and `_merge(semantic=True)` sets `route = summary`, so deeper directory merges accumulate unnormalized magnitudes and drift radius bounds.
     - When `fix_rc5=True`, normalize every level's `route` descriptor (`route = key` after `F.normalize(route, dim=-1, eps=_NORM_FLOOR)`) at both semantic and directory merge steps AND compute parent `radius` consistently against the normalized `key` and `summary`! Keep `fix_rc5=False` matching frozen `m2_hegel.py` behavior exactly so paired ablations are apples-to-apples.
   - **Decoupled Macro Summary (`macro_summary_proj`)**:
     - Store a dedicated bottom-up weighted macro answer representation (`macro_val`) inside the custom tree bank dataclass (subclassing `NodeBank` carefully so tensor fields subset cleanly in `_revise_events` — keep any non-row-indexed metadata in `__slots__` like `_QuotientNodeBank` does!). Compute `macro_val` from leaf redacted page representations (`macro_proj(pages)` pooled upward by child span weights).
     - **STRICT ZERO LEAKAGE**: `macro_val` is computed EXCLUSIVELY from the redacted public `pages` passed into `index()` (which come from `archive` redacted embeddings, NEVER from private payloads, future tokens, or target labels!).
   - **Pure Quotient Physical Portals (`portal_mode: Literal["off", "pure", "sham"] = "off"`, `init_tau: float = 0.55`)**:
     - Do **NOT** use legacy `m2_hegel` toll/affine gauge edges (`_edges()`): override to emit **zero** legacy gauge/toll edges!
     - When `portal_mode in ("pure", "sham")`, attach `EquivalencePartitioner` (imported read-only from `hegelkv.quotient.equivalence`, initialized inside `fork_rng` so base RNG matches `portal_mode="off"`!).
     - Group valid postable asymmetric tree nodes into quantized span-length levels (`bucket = floor(log2(span_pages)).clamp(0, 6)`), run `EquivalencePartitioner` across those groups (safely handling empty/singleton buckets and variable widths per row!), and emit pure physical `Kind.EDGE` portals (`err_eps=0, lip_L=1, is_edge=True`)!
     - Enforce **pure physical portals**: `quotient_peer_valid` is NEVER set (or always False), so vertical peer-score override rate **`ovr == 0.0` strictly**!
     - Expose `set_quotient_off(flag: bool)`, `set_sham_quotient(flag: bool)`, `reset_quotient_stats(...)`, `quotient_active_rate()`, and `quotient_override_stats()` matching `train_eval.py`'s existing telemetry hooks!
     - Support `portal_warmup_steps: int = 0` (driven by a clean training-step hook in the runner/model so steps `0..warmup-1` run with `quotient_off=True` and steps `>= warmup` release pure portals).
   - **Stable Span IDs Compatibility**: Keep `m2_hegel`'s exact stable span encoding (`start + ((end - start) << 24) + dir_bit`) so `train_eval._candidate_spans(..., topology="m2_hegel")` works out of the box!

2. **`SufficientEarlyStopExecutor(HegelKVExecutor)`**:
   - **Dedicated Macro Sufficiency Readout Head (`o_inner`)**:
     - Maintain `self.macro_head` mapping `cat([remapped, stop_summary, stop_macro_val, stop_radius, route_entropy])` -> `[n_classes]` (dimension safe for `cfg.state_dim`, `cfg.n_classes`).
     - When a query executes `Kind.STOP` (without reading leaf payloads), record its `stop_node` index (row-safe!), `stop_summary`, `stop_macro_val`, `stop_radius`, and `route_entropy` (Shannon entropy of the feasible softmax distribution at the stop decision).
     - Produce `o_inner = self.macro_head(...)` and blend/replace `public` logits for stopped queries via a learned sufficiency gate (or direct replacement when `use_o_inner=True`), ensuring `o_inner` is **used at eval time with zero leaf reads**!
   - **Training-Time Outer Dropout (`outer_dropout_p: float = 0.25`) + Sufficiency Distillation Loss**:
     - During `self.training` ONLY (exact zero effect at `eval()`!), whenever a query has a valid `STOP`-eligible internal node (`Kind.STOP` valid AND `not available` / or public macro query — **CRITICAL ANTI-CHEATING**: NEVER inspect `targets.slice_id` or `targets.is_public` inside `forward()`! Apply uniformly to any `STOP`-eligible public candidate node or compare `o_inner` on the active internal node against the detached leaf-read `public` logits when the beam actually descended to a leaf!), add a differentiable sufficiency loss `lambda_suff * (KL(sg(p_leaf) || p_inner))` or direct task CE via `outer_dropout` masking!
     - Specifically:
       - Compute `o_inner` for the best valid `Kind.STOP` node on the frontier **at training time** when `STOP` is valid (using only public node summaries + `macro_val` + `remapped` + `radius` + `H_route`), and add a small auxiliary consistency/distillation term `0.25 * F.kl_div(o_inner.log_softmax(-1), leaf_logits.detach().softmax(-1), reduction="batchmean")` when the query also reads a leaf (never reading labels!).
       - Additionally, when `outer_dropout_p > 0` during training and a query's candidate slate has both `STOP` and non-`STOP` choices AND `rand < outer_dropout_p`, mask non-`STOP` choices during the forward pass (or route `o_inner` through the task CE!) so `o_inner` MUST directly predict the correct answer from the internal summary whenever `STOP` is feasible — **purely inside `forward()`, strictly label-blind**! Think carefully: on `R1_es`, private queries (`sl1`/`sl3`) MUST read private bytes, so if you force `STOP` blindly on private queries during training, you could hurt `stop_guard` calibration; instead, compute `o_inner` consistency ONLY on queries where `mode_gate` / `available == False` (the model itself decided public!) OR use `self.last_stop_logits` / `o_inner` CE loss in `run_track1.py` ONLY on `public` (`targets.is_public`) queries during training **outside `model.forward()`** (just like `train_eval._candidate_spans(..., allow_public_stop=True)` supervises `STOP` outside `forward()` using `targets.is_public`!).
       - **Best clean design**:
         - Inside `forward()` (100% label-blind): compute `o_inner` at the stopped node (for eval & stopped train steps) and store `self._last_inner_logits` / `self._last_inner_valid` (for the top-1 `STOP` candidate on the earliest eligible node with valid `STOP`, plus the actual chosen `STOP` node). Never touch targets inside `forward()`.
         - Inside `run_track1.py` training loss (supervised, outside `forward()`): when `targets.is_public` AND the stop node is strictly contained inside `targets.accept_spans` (exact same containment criterion as `_candidate_spans(..., allow_public_stop=True)`!), apply **Outer Dropout** (`p = outer_dropout_p`) by supervising `o_inner` directly with task CE against `targets.answers` (forcing `macro_head` & internal summaries to become answer-sufficient $Y \perp X_{\text{detail}} \mid M$!)!
         - At `eval()`: zero dropout, zero target access, pure hard `STOP` decision using `o_inner`!
   - **V_AK Aligned Init**: Helper `build_track1_model(arm_name, cfg, ...)` implementing:
     - `t1_rc5_only`: `fix_rc5=True, portal_mode="off", use_o_inner=False` (clean V_AK init)
     - `t1_rc5_oinner`: `fix_rc5=True, portal_mode="off", use_o_inner=True, outer_dropout_p=0.25`
     - `t1_full_asym_portal`: `fix_rc5=True, portal_mode="pure", use_o_inner=True, outer_dropout_p=0.25`
     - `t1_full_asym_portal_warm`: same as `t1_full_asym_portal` with `portal_warmup_steps=800` (on 1600-step R3; configurable via CLI flag!)
     - `t1_sham`: same as `t1_full_asym_portal` with `portal_mode="sham"`
     - `t1_norc5_control`: `fix_rc5=False, portal_mode="off", use_o_inner=False` (matches frozen `m2_hegel` RC5 defect as an exact local control!)
     - Also support optional `use_poincare: bool = False` (or `geometry="poincare"` reusing `PoincareHierarchy` from `hegelkv.modules.m4_vanilla` cleanly — so on `R3` and `R6-v4` we can test `AsymPortalTree` with Poincaré geometry too!). Default `t1_full_asym_portal` on `R3` uses `PoincareHierarchy` so it is directly comparable to `V_AK_portal_pure` (`95.64% / 95.81%`). Support `--geometry default|poincare` explicitly in `run_track1.py`!

### 2. `hegelkv/v4/run_track1.py`
Clean standalone CLI runner importing frozen helpers from `hegelkv.train_eval` and `hegelkv.r6_qwen_adapter` without modifying either:
- `--regime {r1_early_stop, r3_compact, r6_v4}`
- `--arm {t1_norc5_control, t1_rc5_only, t1_rc5_oinner, t1_full_asym_portal, t1_full_asym_portal_warm, t1_sham}`
- `--geometry {default, poincare}`
- `--seed`, `--steps`, `--phases`, `--eval-lens`, `--eval-pairs`, `--eval-split`, `--batch-pairs`, `--lr`, `--grad-clip`, `--lambda-route`, `--lambda-event`, `--lambda-suff`, `--outer-dropout-p`, `--stop-cost`, `--portal-warmup-steps`, `--route-warmup-steps`, `--model-path`, `--synthetic`, `--amp`, `--device`, `--output-json`, `--ckpt-dir`, `--save-every`
- For **`r1_early_stop`**: call `bench_suite.sample_batch("r1", variant="early_stop", ...)`, compute per-slice accuracy (`sl0_acc` = `calm_macro`, `sl1_acc`, `sl2_acc`, `sl3_acc`), `priv_acc`, `stop_rate_by_slice` (`stop0..3`), `early_stop_selectivity`, `depth_mean`, `depth_std`, `j_rt`, `hop_rate`, `ovr`.
- For **`r3_compact`**: run full `4K` + `16K-ZS` OOD eval + `physical_edge_drop` replay (exact same schema/metrics as `T8b_entry.py` / `train_eval.py`: `accuracy`, `branch_B/E/D/F`, `df_flips`, `j_rt`, `depth_std`, `hop_rate`, `quotient_active_rate`, `quotient_override_rate`, `q_drop`, `interchange`).
- For **`r6_v4`**: reuse `hegelkv.r6_qwen_adapter` (`KVBindHierEngine`, `_load_qwen`, `_qwen_pair`, etc.) by temporarily patching `build_arm` via a clean context manager (NEVER mutating repo files!) and running `--frozen-frontend kvbind_hier --route-warmup-steps 150`. Log `paired_route_acc`, `paired_switch_rate`, `unrelated_ctrl_acc`, `route_exact_acc`, `j_rt`, `hop_rate`, `ovr`, `aux_ce`.
- Write atomic JSON (`allow_nan=False`). Also ensure all `result.json` files include `track: "track1"`, `arm`, `regime`, `seed`, `geometry`, `fix_rc5`, `portal_mode`, `use_o_inner`, `commit_sha`.

### 3. `hegelkv/tests/test_v4_track1.py`
Thorough pytest suite (CPU + auto CUDA tests when available):
1. `test_rc5_norm_invariance_and_bounds`: Verify `fix_rc5=True` keeps every merged directory node's `route` descriptor L2-norm `~ 1.0` (tolerance `1e-3`) across 5 merge depths, whereas `fix_rc5=False` can drift away from `1.0`.
2. `test_zero_future_token_leakage`: Modifying tokens after `cut` produces bitwise zero change in outputs/bank/telemetry.
3. `test_macro_val_redacted_from_private_bytes`: Changing private payload bytes (`>= syntax.NIBBLE`) inside archive pages leaves `bank.key`, `bank.summary`, and `bank.macro_val` bitwise unchanged.
4. `test_pure_portals_zero_ovr_and_sham_diff`: Verify `portal_mode="pure"` has `ovr == 0.0`, active quotient rate `> 0` on non-degenerate pages, zero legacy gauge/toll params, and `portal_mode="sham"` produces strictly different donor peers than `pure`.
5. `test_o_inner_grad_flow_and_eval_zero_dropout`: Verify `o_inner` receives nonzero gradients under sufficiency supervision, `outer_dropout_p` has zero effect in `eval()` mode, and `STOP` reads zero leaf tokens.
6. `test_r1_es_and_r3_and_r6_synthetic_smoke`: End-to-end tiny forward + backward + loss + JSON write for `r1_early_stop`, `r3_compact`, and `r6_v4 --synthetic` with zero NaN/Inf.
7. `test_protected_files_zero_diff`: Skip if git unavailable, otherwise check protected files have zero unstaged/staged diff vs `HEAD`.

## Verification Before Finishing
1. Run `pytest -q hegelkv/tests/test_v4_track1.py` (CPU) and verify ALL pass.
2. Run a 2-step CLI smoke of `run_track1.py` on `r1_early_stop`, `r3_compact`, and `r6_v4 --synthetic` outputting to `/tmp/t1_smoke_*.json` (verify valid JSON, no NaN, clean up `/tmp/t1_smoke_*.json`).
3. Confirm `git status --short` shows ONLY the 3 whitelisted files.
4. Commit cleanly on `v4/track1-asym-portal` with message `v4(track1): add RC5-fixed asymmetric tree, o_inner macro sufficiency, and pure quotient portals`.
5. Print a concise summary of files created, test results, and commit SHA.
