# Tier-L Read-Only Post-Build Forensic Audit — Batch 002 (`remapkv/phase2_*.py`, Pre-Pilot Gate)

Please respond entirely in **English**. You are running in **`read-only` sandbox** (`--fresh`). Do NOT modify any files.

## Mission
Audit ALL newly built Phase II files (`remapkv/phase2_benchmark.py`, `remapkv/phase2_models.py`, `remapkv/phase2_experiment.py`, `remapkv/tests/test_phase2.py`, and smoke JSONs under `remapkv/runs/phase2_gate2/`) against `md/MEIS_v2_1_remapkv_plan.md` and `workflow/ROADMAP.md` BEFORE we authorize the live multi-seed 4K/16K Gate 2 pilot sweep.

## Mandatory Forensic Checks
1. **Zero Strawman & Arm Fairness (`A0 / A1 / A2 laNSA / A3 Residual / A4 ReMapKV / A7 Slot Resolver`)**:
   - Inspect `A2` (`lansa_gdn_nsa`): Is it a genuinely faithful, strong Gated DeltaNet (`arXiv:2412.06464`: ShortConv1D, L2 keys, input-gated decay + delta step, chunkwise upper-triangular WY) interleaved 1:1 with the identical Block-2 NoPE sparse+local reader? Flag ANY subtle handicap or implementation bug that could artificially weaken `A2`!
   - Inspect `A3` vs. `A4`: Confirm IDENTICAL `(M, G)` state, update rule, support estimator, admission MLP, parameter count, and supervision — differing ONLY in residual injection (`A3`) vs. dedicated query side-channel (`A4`).
   - Inspect `A7` (`slot_resolver`): Confirm raw-token-only operation (no parsed IDs!), matched persistent state bytes (`2 * S_slots * d_h == 2 * d_h^2`), and non-strawman differentiable update.
   - Verify exact serial-stage parity (`1` recurrent + `1` sparse for `A2/A3/A4/A7`), parameter parity (`±8%`), and identical `route_only` supervision across ALL 6 arms.
2. **Deadzone Gradient Flow & Trainability Check (CRITICAL!)**:
   - In `route_only` mode (NO `L_event`!), inspect `AdmissionHead` + `deadzone_gate(logits, tau=0.5)` in `A3`/`A4`: does the deadzone kill gradients on half the tokens at step 0, or do gradients cleanly reach `AdmissionHead`, `M`, `P_Q`, `W_a`, `W_b`? Also check if `A2` GDN's chunkwise WY and `A4` Mode W chunkwise WY have any numerical/gradient trap at 4K/16K!
   - Inspect `phase2_benchmark.py`'s archive/stream/query structure: verify whether the 2-Block architecture can actually learn to solve the 4-byte payload copy + 2-token XOR modality + alias revision task within the pilot step budget (e.g., check if `ShortConv(k=4)` + 2 blocks can bind 2-token composite `REC_ID_0, REC_ID_1` and 2-token XOR `(MOD_A, MOD_B)` cleanly, and flag any structural impossibility!).
3. **Anti-Cheating, Leakage & Counterfactual Intervention Audit**:
   - Verify ZERO payload leakage into archive page address summaries `a_b` or post-archive shortcuts.
   - Verify ZERO single-token or linear bag-of-tokens modality spoiler on the 2-token XOR `(MOD_A, MOD_B)` scheme.
   - Inspect `swap_recurrent_state`, `swap_post_fork_kv`, and `swap_address_correction`: confirm they are genuinely decoupled, causal, non-vacuous, and actually control for `Compute, Commit, Retrieve` (`2612.23920`).
   - Verify strict causal invariance on ALL 6 arms and cached-decode equivalence against full forward pass.
4. **Scope & Frozen Integrity**:
   - Confirm ZERO edits to Batch 001 core/tests (`25597d1`) or frozen MEIS v1 files, and ZERO HOLD components (`A5/A6`, Quest, 4-branch fusion, fetch-skipping, Option B, Regime 2).

Output a crisp verdict (`PASS` / `CONDITIONAL_PASS` / `FAIL`) with exact `p0_count`, `p1_count`, `file:line` citations, and JSON disposition authorizing (or blocking) the live Phase II multi-seed pilot.
