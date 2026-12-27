# Neon Surgical Harness Prompt — Turn-5 Pre-Pilot Harness Upgrades (`P0-PILOT-01`, `P0-CONFIRM-01`, Mechanistic Diagnostics & Trained-Checkpoint Triton Parity)

**Response Language**: Respond strictly in English.

## 1. Objective
ChatGPT Web `6.3 Astra Pro` issued a Turn-5 **`CONDITIONAL GO`** (`workflow/03_diagnosis/batch_003_stage4b/07_web_turn5_diagnosis.md`) authorizing our cluster-parallel **3-seed 4K pilot** (`seeds 11, 12, 13`, `3,000` fresh cosine steps, `B=4`, all 6 arms `A0, A1, A2, A3, A4, A7`, both `standard_revision` and `residual_contention` $\eta=1$) plus our **Init × Local-LR / mechanistic diagnostics** once two concrete P0 harness gaps and three clean diagnostic toggles are implemented.

Implement ALL specifications below cleanly, add comprehensive unit + CUDA regression tests, run the full `pytest -q remapkv/tests/` suite, and leave changes uncommitted (Neon will run a fresh `read-only` audit, commit, push, sync to cluster, and launch the pilot).

## 2. Hard Freeze Constraints (ZERO VIOLATIONS)
- ZERO changes to frozen MEIS v1 directories (`phase1_mvp/`..`phase5_evaluation/`, `paper*/`, `boxing-gym/`, `reference/`).
- ZERO changes to `remapkv/phase2_benchmark.py` (SHA-256 MUST stay `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`).
- ZERO changes to existing frozen test files (`test_gate0_math.py`, `test_benchmark_phase1.py`, `test_phase2.py`) — ALL existing 249 tests MUST continue to pass with ZERO modifications!
- Keep all 40 `tl.dot` calls in `remapkv/triton_scans.py` at `allow_tf32=False` and keep single-token `decode_step` / `profile_decode` unchanged and fair across arms.

## 3. Allowed File Whitelist
- `remapkv/phase2_models.py`
- `remapkv/phase2_experiment.py`
- `remapkv/triton_scans.py` (ONLY if needed for lightweight fallback-count telemetry — do NOT alter any kernel math!)
- `remapkv/scripts/build_pilot_manifest.py`
- `remapkv/tests/test_triton_and_sharding.py`

## 4. Exact Technical Requirements

### Requirement 1 — `P0-PILOT-01`: Dev Panel, Plateau Screening, Nuisance-Write Mass, `initial_state_sha256` & Backend Telemetry in `run_arm()` + Resume
Currently `run_arm()` in `remapkv/phase2_experiment.py` trains without dev checkpoints, plateau screening, `initial_state_sha256`, nuisance-write mass, or runtime backend provenance. Upgrade `run_arm()` and `train()` cleanly (100% backward-compatible with all existing CLI calls & tests!):
1. **Optional Dev Checkpoints**:
   - Add `--dev-checkpoints <csv>` (e.g. `500,1000,1500,2000,2500,2750,3000`, default empty `""` so existing smoke/unit tests stay fast and unchanged!) and `--dev-pairs <int>` (default `1024`).
   - Use a deterministic disjoint dev seed per training seed: add `"dev": base + 15_000_000` to `_data_seeds()` ONLY when `dev_checkpoints` is nonempty (wait: check if frozen `test_phase2.py` asserts exact `data_seeds` keys! If yes, keep `_data_seeds()` unchanged when `dev_checkpoints` is empty and add `"dev": base + 15_000_000` ONLY when `dev_checkpoints` is set — check `test_phase2.py` first!).
   - At each checkpoint step in `dev_checkpoints`, evaluate on `dev_pairs` (`swaps=False`, computing `route_ce` just like `stage4b_canary.py`!), append `{"step": step, **stats}` to `dev_panel`, and print a compact unbuffered summary line (`P(H)`, `P(Y|H)`, `P(Y)`, `route_ce`, and local acc if present).
   - **Plateau screening**: When `len(dev_panel) >= 3`, compute `plateau` on the last two intervals `(panel[-3] -> panel[-2], panel[-2] -> panel[-1])`:
     - `passed`: both intervals satisfy `abs(dy) < 0.02` AND `abs(dce) < 0.05` (matching Stage 4B).
     - `strict_1pp_passed`: both intervals satisfy `abs(dy) < 0.01` AND `abs(dce) < 0.05` (Turn-5 diagnostic).
   - **Checkpoint/Resume Persistence**: Save `dev_panel` inside the atomic training checkpoint (`ckpt_*.pt`) and restore it on `--resume-from` so an interrupted run preserves every earlier dev checkpoint cleanly without re-evaluating past steps!
2. **`initial_state_sha256`**:
   - Compute `shared_reader_sha256(model.state_dict())` immediately after optional `load_shared_reader_state_dict` (and before training starts), save it in both the checkpoint and the final run record (`result["initial_state_sha256"]`).
3. **Nuisance-Write Mass per Sequence**:
   - During the final primary `evaluate(..., swaps=True, retain_pairs=model.serial)` call in `run_arm()`, measure `nuisance_write_mass_per_seq` (`archive_header`, `filler`, `rejected_clause`, `valid_event`, `nuisance_total`) on the exact same forward pass (reusing the clean hook logic from `stage4b_canary.py` — note: make sure `paired_outcomes` stays in the production format `"0123..."` required by `gate2()` and `_validate_primary()`!). Save as `result["nuisance_write_mass_per_seq"]` (None for `A0`).
4. **Effective Scan Backend Telemetry (Addresses Turn-5 P1)**:
   - Track Triton launch counts and fallback events per family (`editable`, `gdn`, `slots`) during `run_arm()` (add a tiny read-only helper `fallback_events()` / `backend_snapshot()` in `remapkv/triton_scans.py` returning counts/keys of any runtime fallbacks without changing any kernel code!).
   - Record `result["scan_backend"] = {"triton_disabled": ..., "launches_delta": ..., "fallback_count_delta": ..., "fallback_keys": ...}` AND pin `"triton_fallback_count"` (or fallback flag) in checkpoint identity so an unexpected JIT fallback during a run is explicitly visible and cannot silently flip across resume!

### Requirement 2 — `P0-CONFIRM-01` + `A1` Transfer Check + Fréchet / Collateral Shard Guards
1. **Absolute Contention Validity Gate in `gate2()` (`HOLD_INVALID_CONTENTION`)**:
   - In `remapkv/phase2_experiment.py:gate2()`:
     - For `regime == "residual_contention"`, in addition to the existing relative `<= 1 pp` local-probe non-inferiority guard, compute the absolute local floor across ALL eligible serial arms (`A2, A3, A4, A7`), ALL training seeds, and BOTH worlds (`local_probe_accuracy` and `local_control_accuracy` when present — fallback to `local_probe_accuracy` only for legacy rate-only unit tests in frozen `test_phase2.py` where `local_control_accuracy` wasn't populated!):
       - Check `test_phase2.py:1661` (`test_gate2_local_guard_applies_to_both_routes`)! Make sure frozen `test_phase2.py` stays 100% green! (Check what local accuracy values `test_phase2.py:1661` passes: if it passes values >= 0.90 or < 0.90, inspect it BEFORE editing `gate2()`!).
       - When `eligible` confirmation is being evaluated (or for any full non-legacy trial-backed `residual_contention` run where `not _rate_only(run)`): require:
         1. `local_loss_weight == 1.0` (if stored in run/arguments; reject `eta != 1` such as `eta=0` as diagnostic-only, NOT eligible for confirmation!),
         2. `calibrate_local is True` and `reader_warmup is True` (when arguments are present in shard/merger/load_prior),
         3. `min_{a in (A2,A3,A4,A7), s in seeds, w in (ctrl, rev)} A_local(a, s, w) >= 0.90`.
       - Record `"contention_valid": bool` and `"min_serial_local_accuracy": float | None` in the `gate2` report!
       - If `regime == "residual_contention"` and `not contention_valid` (on any non-smoke ready run that would otherwise reach `PILOT_3SEED_PRELIMINARY`, `GATE2_CONFIRMED_PASS`, or `GATE2_CONFIRMED_STOP`): set `report["quality_route"] = False`, `report["efficiency_route"] = False`, `report["eligible_at_length"] = False`, `report["status"] = "HOLD_INVALID_CONTENTION"`, with clear `reason`!
       - Also check `load_prior()` and `merge_shards()`: propagate `arguments` (`local_loss_weight`, `calibrate_local`, `reader_warmup`, `isolate_local_qkv`, `centered_va_loss`) cleanly so `eta=0` or diagnostic runs (`isolate_local_qkv=True` or `centered_va_loss=True`) can NEVER reach `GATE2_CONFIRMED_PASS`!
2. **Fréchet Lower & Upper Bounds + Mandatory Collateral Marginals in `_validate_primary(..., check_marginals=True)`**:
   - When `check_marginals=True` (used by `_validate_shard`, `merge_shards`, `load_prior`):
     - Require `unrelated_control_accuracy`, `unrelated_revision_accuracy`, and `unrelated_degradation_pp` to be present (and consistent within `1e-9`) whenever `unrelated_degradation_pp` is present in `primary`!
     - Enforce BOTH Fréchet bounds on joint vs marginal probabilities whenever both marginals `(p_c, p_r)` are present:
       `max(0.0, p_c + p_r - 1.0) - 1e-12 <= p_paired <= min(p_c, p_r) + 1e-12`
       for both `paired_both_correct` vs `(control_payload_accuracy, payload_exact_accuracy)` and `paired_pages_both_correct` vs `(control_page_accuracy, target_page_accuracy)`.
3. **Include `A1` in Stage C1B Transfer Checks (`_TRANSFER_ARMS`)**:
   - Extend `_transfer_checks()` and `_TRANSFER_ARMS` in `phase2_experiment.py` from `("A0", "A2", "A3", "A4", "A7")` to `("A0", "A1", "A2", "A3", "A4", "A7")` so every 6-arm pilot/confirmation verifies `A1`'s step-0 transfer too (keep `_valid_reader_check` checking all 6 arms; update our test fixture `_reader_fixture(True)` in `test_triton_and_sharding.py` accordingly).

### Requirement 3 — Independent `--local-lr-scale` + Two Opt-In Mechanistic Diagnostic Flags
1. **`--local-lr-scale <float>`**:
   - Add `--local-lr-scale` to `phase2_experiment.py` (default `None` -> resolves to `reader_lr_scale` when `calibrate_local=True`, else `1.0` — 100% backward compatible with `test_only_joint_warmup_protects_local_reader_learning_rate` in frozen `test_phase2.py`!).
   - In `_train_optimizer()`: assign `_WARM_LOCAL_PREFIXES` (`reader.local.`, `local_head.`) to its own LR group at `args.lr * local_lr_scale` (when `local_lr_scale != 1.0`, or fast group when `local_lr_scale == 1.0`) independently of `reader_lr_scale` and `calibrate_local`!
   - Include `local_lr_scale` in `_protocol`, checkpoint identity, output filename (when explicitly overridden from default), `load_prior()`, and `build_pilot_manifest.py`!
2. **Diagnostic Control 1 — `--isolate-local-qkv` (for `A3` only, default `False`)**:
   - Add `isolate_local_qkv: bool = False` kwarg to `Phase2Model.__init__` (raise `ValueError` if `True` on any arm other than `"A3"`).
   - In `Phase2Model._run`: when `self.isolate_local_qkv` is `True` (only on `"A3"`):
     - Compute `first_clean = self.first_ffn(x)` and `z_clean = self.second_norm(first_clean)`.
     - Compute local KV bank `kv = self.reader.local.keys_values(z_clean, all_pos)` (and archive `self._archive(prefix, z_clean, pages, masked_embeddings)`? Wait: keep archive from `z` as Turn-5 §3.2 specifies: *"Residual and archive: Original / Unchanged; Local Q/K/V: From $z_0$; Remote query: $W_Q z_\delta$"*! Let's follow Turn-5 §3.2 EXACTLY: compute `local` branch query/keys/values from `z_0 = second_norm(first_ffn(x))`, while `remote_q`, `archive`, and `residual` stay on `first = first_ffn(x + delta)`, `z = second_norm(first)`!).
     - Cleanly pass optional `local_query=select(z_clean)` to `NoPESparseRemotePlusLocalAttention.forward(...)` (default `None` -> uses `x`, zero overhead when disabled!).
   - Mark any run with `--isolate-local-qkv` as diagnostic-only (cannot be used with `--confirm` or pass `gate2()` confirmation).
3. **Diagnostic Control 2 — `--centered-va-loss` (for residual arms `A2/A3/A7`, default `False`)**:
   - In `lexical_alignment_losses(model, batch, out, projections, *, centered_va=False)`:
     - When `centered_va=True` and `model.serial` and `model.arm != "A4"`: instead of `F_Q(direction)` (`model.reader.remote_q(model.second_norm(model.first_ffn(direction)))`), evaluate the centered query displacement around an observed query context `x_ctx` (the detached pre-first_ffn hidden state at the query rows / clause rows — specifically `F_Q(x_q + direction) - F_Q(x_q)` where `x_q` is the mean or matched query-row input to `first_ffn` from the actual forward pass, keeping the exact same lexical labels and negative page set!).
   - Mark any run with `--centered-va-loss` as diagnostic-only (cannot be used with `--confirm` or pass `gate2()` confirmation).

### Requirement 4 — `build_pilot_manifest.py` Upgrades + Trained-Checkpoint Triton Parity Test
1. **`remapkv/scripts/build_pilot_manifest.py`**:
   - Add CLI options: `--dev-checkpoints` (default `"500,1000,1500,2000,2500,2750,3000"` for pilot/confirm), `--dev-pairs` (default `1024`), `--stress-pairs` (default `256` for pilot/confirm), `--local-lr-scale` (optional float), `--calibrate-local` (optional explicit override for `B1/B2` C1-on-tagged-inputs ablation: `argparse.BooleanOptionalAction`, default `None` meaning `True` iff `regime == "residual_contention"`), `--isolate-local-qkv`, `--centered-va-loss`.
   - Ensure `local_lr_scale` and `calibrate_local` / diagnostic flags are reflected in the unique `condition` directory and `signature` so `B1/B2/B3/B4` jobs never collide on `ckpt_dir` or `result_dir`!
   - Update default `--arms` to `"A0,A1,A2,A3,A4,A7"` (still overridable via `--arms`), and verify our Turn-5 command generates clean valid JSONL accepted by `scheduler.py`!
2. **New Tests in `remapkv/tests/test_triton_and_sharding.py`**:
   - **Trained-checkpoint Triton parity test (CUDA)**: Train `A2, A3, A4, A7` for 20 steps (`matched_eta1`, `L=512`), then compare Triton vs `REMAPKV_DISABLE_TRITON=1` on fresh forward outputs, write gates (`alpha` / `event_logits`), selected top-1 pages, and all parameter gradients (assert tight parity!).
   - **Dev panel + plateau + nuisance-write + backend telemetry + resume test**: Verify `run_arm()` populates `dev_panel`, `plateau` (`passed` & `strict_1pp_passed`), `initial_state_sha256`, `nuisance_write_mass_per_seq`, `scan_backend`, and preserves `dev_panel` identically across checkpoint interruption & resume!
   - **`P0-CONFIRM-01` counterexample regression test**: Reproduce the exact Turn-5 chance-level `1/64` local accuracy counterexample AND `eta=0` counterexample and assert `gate2()` / `merge_shards()` returns `HOLD_INVALID_CONTENTION` (`eligible_at_length=False`, `quality_route=False`, `efficiency_route=False`)!
   - **Fréchet lower-bound & mandatory collateral marginal test**: Verify `p_c=0.9, p_r=0.9, p_paired=0.5` is rejected (`max(0, 0.9+0.9-1)=0.8 > 0.5`) and missing collateral marginals are rejected!
   - **`--local-lr-scale`, `--isolate-local-qkv`, `--centered-va-loss` tests**: Verify exact LR group assignment for all 4 cells `B1..B4`, exact `A3` local-QKV isolation (changing `delta` leaves `local_output` bit-for-bit invariant while still shifting `route_logits`!), and valid finite gradients on `--centered-va-loss`!
   - **Updated `build_pilot_manifest.py` test**: Verify all 36 Turn-5 pilot jobs + 4-cell `B1..B4` ablation jobs have unique `ckpt_dir`/`result_dir`/`signature` and pass `parse_args()`.

## 5. Required Verification Before Returning
1. Run full `pytest -q remapkv/tests/` on local CUDA — ALL existing 249 tests + ALL new tests MUST PASS (`0 failed, 0 skipped`).
2. Verify `sha256sum remapkv/phase2_benchmark.py` == `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`.
3. Verify `git diff --name-only` touches ONLY files in the whitelist above (ZERO edits to frozen MEIS v1 files or frozen test files!).
4. Do NOT commit (Neon will run a fresh `read-only` audit, commit, push, sync to cluster, and launch the 16K preflight + 3-seed 4K pilot!).
