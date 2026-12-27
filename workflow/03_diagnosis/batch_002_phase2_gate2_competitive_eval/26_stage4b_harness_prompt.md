# Neon Surgical Harness — Stage 4B (Turn-4 RNG Confound Fix, Standalone Local+Remote Calibration & Matched 2,000-Step 4K Canary Runner)

You are implementing the exact Turn-4 `CONDITIONAL GO` specification (`workflow/03_diagnosis/batch_002_phase2_gate2_competitive_eval/24_web_turn4_diagnosis.md`, triaged in `25_neon_triage_web_turn4.md`).

**Language Requirement**: All code, comments, docstrings, and your final report MUST be written strictly in **English**.

## 1. File Whitelist (STRICT — Do NOT Edit Outside This List)
- `remapkv/phase2_models.py`
- `remapkv/phase2_experiment.py`
- `remapkv/stage4b_canary.py` (NEW dedicated Stage 4B diagnostic runner)
- `remapkv/tests/test_phase2.py`
- Regenerated smoke ledgers ONLY if needed by RNG order change: `remapkv/runs/phase2_gate2/smoke_standard_revision_route_only_4096.json` and `remapkv/runs/phase2_gate2/smoke_residual_contention_route_only_4096.json`

**Hard Anti-Drift Ban**:
- DO NOT modify `remapkv/phase2_benchmark.py` (we MUST keep the existing random-lag `32..64` local-probe benchmark 100% unchanged per Turn-4 Q2.2 Priority 1!).
- DO NOT modify Batch 001 files or any frozen MEIS v1 file.
- DO NOT launch the full 2,000-step Stage 4B 4K canary inside this coding task (ONLY implement, test via `pytest`, and verify Step 1 standalone local+remote calibration on CUDA passes `remote >= 99.5%` AND `local >= 90.0%`!).

## 2. Exact Required Changes

### A. `remapkv/phase2_models.py` — Fix Cross-Regime RNG Confound & Extend `StandaloneCopyReader` for Stage C1B Joint Local+Remote Calibration
1. **Fix `Phase2Model.__init__` RNG Confound**:
   - Move `self.local_head = nn.Linear(d_model, 64) if local_probe else None` to the **VERY END** of `Phase2Model.__init__` (AFTER `self.blocks`, `self.first_norm`, `self.first_ffn`, and `self.memory`)!
   - Result: initializing `Phase2Model(arm, local_probe=True)` and `Phase2Model(arm, local_probe=False)` with the same seed produces **100% byte-identical** weights on ALL shared layers (`embedding`, `second_norm`, `reader`, `second_ffn`, `final`, `payload`, `blocks`, `first_norm`, `first_ffn`, `memory`)!
2. **Extend `StandaloneCopyReader` for Stage C1B Joint Remote-Copy + Local-RoPE Calibration (ZERO Recurrent Parameters)**:
   - Add optional `local_probe: bool = False` to `StandaloneCopyReader.__init__`: when `local_probe=True`, attach `self.local_head = nn.Linear(d_model, 64)` at the end of `__init__`.
   - Keep `StandaloneCopyReader` strictly **zero-recurrent** (ONLY the shared non-recurrent modules present identically across ALL 6 arms: `embedding`, `second_norm`, `reader` [which already contains BOTH `reader.local` RoPE attention and remote archive reader!], `second_ffn`, `final`, `payload`, plus `local_head` when `local_probe=True`).
   - Add a `forward_local(self, tokens, positions, *, perturbation_scale=0.0)` (or unified `forward(..., local_tokens=...)`) method on `StandaloneCopyReader` that runs the **exact** 2-block `A4`-compatible non-recurrent local RoPE path on a 128-token tagged suffix window (`[filler..., LOCAL_TAG_OPEN, rel, REL_START + local, filler..., LOCAL_QUERY, QUERY_OPEN, alias, rel, QUERY_CLOSE]` with random lag `32..64` matching `phase2_benchmark.py` lines 406–410 AND including a dummy 16-token random archive page so the exact `reader(z, positions, kv, archive, correction=perturbation)` fusion pathway `fuse -> mix -> second_ffn -> final -> local_head` is calibrated end-to-end — including realistic random `perturbation_scale` on `remote_q`!).
   - **CRITICAL CHECK**: Remember `6.3 Astra Pro`'s constructive RoPE counterexample! With `num_local_prefix_blocks = 0`, in `Phase2Model` (for `A2/A3/A4/A7`), `z = second_norm(first_ffn(x))` before `reader.local`, whereas `A0`/`A1` have `LocalBlock` and no `first_ffn`. Inside `StandaloneCopyReader` (which intentionally excludes `first_ffn` so it transfers neutrally to `A0/A1/A2/A3/A4/A7`), `z = second_norm(embedding(tokens))`!
   - WAIT A SECOND! Check whether `first_ffn` (which is a residual block `x + net(x)`) disrupts the transferred `reader.local` weights on `A2/A3/A4/A7` at step 0!
     - Because `first_ffn(x) = x + net(x)` has a skip connection, `z = second_norm(x + net(x))` preserves `x` (and during Stage C2 training, `first_ffn` adapts quickly!). Still, verify directly in CUDA Step 1 that after loading the Stage C1B checkpoint into `Phase2Model(arm, local_probe=True)` (`A0, A2, A3, A4, A7`), **remote copying stays `>= 99.5%`** AND **local calibration on `StandaloneCopyReader` reaches `>= 90.0%` on held-out 4K-generated `residual_contention` suffixes in BOTH control and revision worlds** (and check step-0 transferred accuracy on `A0/A2/A3/A4/A7` too)!
   - Update `shared_reader_state_dict(model)` and `load_shared_reader_state_dict(model, state)`: if `local_head` is present in `state` AND on `model`, include `local_head.weight` and `local_head.bias` in the shared whitelist & SHA-256 hash; if `local_head` is absent on `state`, keep 100% backwards compatibility with Stage C1!

### B. `remapkv/phase2_experiment.py` — $\eta$ Local-Loss Weight, Post-Fusion `D_local_swap`, & Stage C1B Warmup
1. **Add `local_loss_weight: float = 1.0` ($\eta \ge 0$)**:
   - In `loss_terms(out, batch, aux_supervision="route_only", *, stratified_event=False, local_loss_weight=1.0)`:
     - Keep `payload_loss = F.cross_entropy(out.payload_logits.flatten(0, -2), batch.gold_payloads.flatten())`.
     - If `out.local_logits is not None and local_loss_weight > 0`: add `local_loss_weight * F.cross_entropy(out.local_logits[:, 0], batch.local_values)` (and ALSO log `"local"` separately in `terms` when `out.local_logits is not None` — wait: check `test_phase2_identical_loss_fairness` which asserts `set(basic) == {"task", "route"}`! So do NOT change the keys of `loss_terms`! Keep `"task"` as `payload + local_loss_weight * local_ce` so all existing tests stay 100% green!).
   - Plumb `--local-loss-weight` (float, default `1.0`, `>= 0`) into `parse_args()`, `train()`, and `load_prior()` (`defaults["local_loss_weight"] = 1.0`). Note: in `train()`, if `model.local_head is not None` and `args.local_loss_weight == 0.0`, `local_head` still exists (identical weights & identical tagged inputs!) while receiving `0` loss gradient (`eta = 0`)!
2. **Add Post-Fusion Local Interference Telemetry in `_interchange()`**:
   - When `base.local_logits is not None and swapped.local_logits is not None`:
     - Compute `local_kl_swap = _kl(base.local_logits[:, 0], swapped.local_logits[:, 0])` ($D_{\text{local}}^{\text{swap}}$ in nats!),
     - Compute `local_flip_rate = (base.local_logits[:, 0].argmax(-1) != swapped.local_logits[:, 0].argmax(-1))`,
     - Compute `local_accuracy_post_swap = (swapped.local_logits[:, 0].argmax(-1) == batch.local_values)`.
     - Include all three in the dict returned by `_interchange()`!
3. **Add `standalone_joint_reader_warmup(device, seed, ...)` (Stage C1B)**:
   - Calibrates `StandaloneCopyReader(local_probe=True)` jointly on:
     - (a) 1-page random 4-byte copy examples (exact same Stage C1 task with `perturbation_scale=1.0`), AND
     - (b) Realistic 128-token tagged local-probe suffixes extracted directly from `generate_batch(..., seq_len=512, regime="residual_contention")` (the final 128 tokens + first archive page, with random lag `32..64` and `perturbation_scale=1.0` on remote query so `reader.local` + `fuse` + `local_head` learns the exact random-lag RoPE selection rule robustly under random remote queries without ever touching a recurrent mixer!).
   - Evaluate held-out accuracy on **fresh `4096`-token `residual_contention` episodes** (256 fresh pairs = 512 episodes, testing BOTH control world and revision world separately!):
     - Require **`remote_copy_exact >= 0.995`** (on 256 fresh perturbed 1-page copy examples), AND
     - Require **`local_control_accuracy >= 0.90`** AND **`local_revision_accuracy >= 0.90`** on 256 fresh 4K `residual_contention` suffixes with `perturbation_scale=1.0`!
   - Also measure and print `local_attention_mass_on_value_token` (the attention weight of `reader.local` onto `tag + 2`), `local_ce`, and step-0 transferred accuracy on `A0/A2/A3/A4/A7`!
   - Add CLI flag `--standalone-joint-check` (and `--calibrate-local` for `--reader-warmup`) so Stage C1B is directly testable from CLI!
   - **CRITICAL CHECK ON `_WARM_READER_PREFIXES` in `train()`**: When `reader_lr_scale != 1.0`, keep `reader.local` and `local_head` at full `lr` (OR test in Stage C1B whether keeping `reader.local` + `local_head` at `lr * reader_lr_scale` preserves the calibrated `>= 90%` local probe better!). Check! Since `reader.local` and `local_head` ARE now pre-warmed by Stage C1B (just like `reader.role` and `payload`), protecting them with `reader_lr_scale` when `calibrate_local=True` prevents early noisy remote gradients from destroying the calibrated local RoPE head! Let's make sure `local_head` and `reader.local` can stay protected cleanly (add `reader.local.` and `local_head.` to `_WARM_LOCAL_PREFIXES` used only when `--calibrate-local` / `calibrate_local=True`!).

### C. `remapkv/stage4b_canary.py` — Dedicated Stage 4B Matched 2,000-Step 4K Canary Runner
Create a clean, standalone CLI module `python3 -m remapkv.stage4b_canary`:
- Runs Turn-4 Stage 4B Step 1 (Stage C1B joint calibration check — fail fast if `remote < 99.5%` or `local < 90.0%`!) followed by Step 2:
  - Locked Stage 4B settings: `arms = ("A0", "A2", "A3", "A4", "A7")`, `seq_len = 4096`, `seed = 0`, `steps = 2000` (fresh cosine schedule!), `batch_size = 4`, `full_admission = True`, `use_read_norm = False`, `aux_supervision = "path_c"`, `soft_fraction = 0.0`, `lr = 0.003`, `reader_lr_scale = 0.15`, `lambda_r = 1.0`, `lambda_e = 2.0`, `lambda_a = 1.0`, `num_local_prefix_blocks = 0`.
  - Supports `--conditions` (default `matched_eta0,matched_eta1,original_standard`):
    - `matched_eta0`: `regime="residual_contention"`, `local_probe=True`, `local_loss_weight=0.0` ($\eta = 0$), Stage C1B shared checkpoint!
    - `matched_eta1`: `regime="residual_contention"`, `local_probe=True`, `local_loss_weight=1.0` ($\eta = 1$), **byte-identical initial weights & byte-identical tagged episodes** to `matched_eta0`!
    - `original_standard`: `regime="standard_revision"`, `local_probe=False`, Stage C1 shared checkpoint (preserving original endpoint cleanly!).
  - **Checkpointed Dev-Panel Evaluation** at steps `500, 1000, 1500, 1750, 2000` on an independent `512`-pair dev panel (`seed = 115_000_000`, disjoint from training `100_000_000` and final eval `110_000_000`!), logging `P(H)`, `P(Y|H)`, `P(Y)`, held-out `route_ce`, `control_page_accuracy`, `target_page_accuracy`, and `local_probe_accuracy` / `local_control_accuracy`, plus automatic Turn-4 plateau check (`|ΔP(Y)| < 2 pp` and `|Δroute_ce| < 0.05` across final two intervals)!
  - **Final Evaluation** on **`1,024` fresh pairs** (`seed = 110_000_000`, disjoint from training & dev panel!):
    - Primary metrics + counterfactual interventions (including new `local_kl_swap` $D_{\text{local}}^{\text{swap}}$, `local_flip_rate`, `local_accuracy_post_swap`),
    - Per-pair boolean arrays (`paired_page_hit`, `paired_copy_exact`, `local_rev_hit`, `local_ctrl_hit`) saved compactly in the JSON ledger so paired discordance / McNemar tests can be computed directly!
    - Key stress slices (`64` pairs each: `modality_only_counterfactual`, `quoted_hypothetical_rejected`, `global_rule_compatible`, `global_rule_incompatible_perm`, `global_rule_plus_local_churn`, `ood_aliases`) + `128`-token CUDA decode profiling + nuisance write mass!
    - Automatically computes and prints the **exact causally-identified interaction** $I = (Y_{A4,1} - Y_{A3,1}) - (Y_{A4,0} - Y_{A3,0})$ (and for `A2`, `A7`) once both `matched_eta0` and `matched_eta1` complete!
  - Saves incremental JSON ledgers after EVERY completed arm under `remapkv/runs/phase2_gate2/turn4_stage4b/`.

### D. `remapkv/tests/test_phase2.py` — New Regression & Integrity Tests
Add tests verifying:
1. **Zero RNG Confound**: For all 6 arms, `Phase2Model(arm, local_probe=True)` and `Phase2Model(arm, local_probe=False)` initialized with the same seed have **100% byte-identical** weights on every non-`local_head` parameter!
2. **Matched $\eta = 0$ vs. $\eta = 1$**: `loss_terms(..., local_loss_weight=0.0)` gives exact `0.0` gradient to `local_head` and matches `standard_revision` loss formula on identical inputs; `local_loss_weight=1.0` produces nonzero finite gradient on `local_head`.
3. **Post-Fusion `D_local_swap` Telemetry**: `_interchange()` reports finite nonnegative `local_kl_swap`, `local_flip_rate`, and `local_accuracy_post_swap` when `local_logits is not None`.
4. **Stage C1B Standalone Joint Reader**: Zero recurrent parameters, identical SHA-256 transfer across all 6 arms with `local_probe=True`, exact `0.0` payload-swap routing invariance.

## 3. Required Verification Commands & Report
1. Run `/usr/bin/python3 -m pytest remapkv/tests/ -q` — ALL tests MUST pass (`0` failed, `0` skipped).
2. Run **Stage 4B Step 1 on CUDA** (`/usr/bin/python3 -m remapkv.phase2_experiment --standalone-joint-check --device cuda`) and verify BOTH **`remote_copy_exact >= 99.5%`** AND **`local_control_accuracy >= 90.0%` & `local_revision_accuracy >= 90.0%`** on fresh 4K `residual_contention` suffixes with `perturbation_scale=1.0` (plus report `local_attention_mass_on_value_token` and step-0 transferred accuracy on `A0, A2, A3, A4, A7`)!
   - *(Note: if Stage C1B calibration works cleanly to >= 90% on unchanged `phase2_benchmark.py`, awesome! Report exact numbers! If even with tuned lr/steps it genuinely cannot reach >= 90% on unchanged `phase2_benchmark.py`, STOP and report exact calibration diagnostics without touching `phase2_benchmark.py`!)*
3. Regenerate the two 4K CUDA smoke ledgers (`standard_revision` & `residual_contention`) and verify `gate2.status == "HOLD"`.
4. Verify zero changes outside the whitelist (`phase2_benchmark.py` SHA-256 unchanged, Batch 001 `9/9` unchanged, frozen MEIS v1 `741/741` unchanged).
