# Neon Surgical Fix Prompt — Track 1 P1 Polish (R6 Capability Honesty, Portal Warmup & Weight-Preserving Sham)

You are polishing **MEIS v4 Track 1** inside `/home/erzhu419/mine_code/MEIS/.meis_v4_wt_t1` (branch `v4/track1-asym-portal`).
Respond strictly in **English**.

## Hard File Whitelist
- **ONLY edit these 3 files**:
  1. `hegelkv/v4/track1_asym_portal.py`
  2. `hegelkv/v4/run_track1.py`
  3. `hegelkv/tests/test_v4_track1.py`
- NEVER modify any other file.

## Required Fixes (Tier-L P1-3, P1-4, P1-5 + P2)
1. **P1-3 — Honest R6 Capability Reporting**:
   - In `run_track1.py` for `regime == "r6_v4"`, record `effective_use_o_inner: False`, `effective_outer_dropout_p: 0.0`, `mode_scope: "route_only"`, and move `last_aux_ce` strictly into top-level `train_diagnostics` (NOT duplicated into every eval-length cell!).
   - Also reject unsupported `r6_v4 --eval-split ood` cleanly before training (P2).
   - Report unavailable `physical_edge_drop` flip fields as `None` (not `0`) when replay is unavailable (P2).
2. **P1-4 — Effective Portal Warmup & Optimizer-Step Counting**:
   - For `t1_full_asym_portal_warm`, default `portal_warmup_steps` to `max(1, args.steps // 2)` when not explicitly overridden, and fail closed if `portal_warmup_steps >= args.steps` (unless an explicit `--allow-eval-only-portal` flag is set).
   - Advance portal warmup counter ONLY on executed optimizer steps (track and log `skipped_amp_steps` when `GradScaler` skips an update!).
3. **P1-5 — Weight-Preserving Sham (`sham_wkeep`)**:
   - Add `portal_mode="sham_wkeep"` (and arm/flag support `--portal-sham-mode {sham, sham_wkeep}` or arm `t1_sham_wkeep`): permutes donor peers exactly like `sham` **while preserving the recipient's original per-slot `peer_weight` tensor** so routing score distributions (`log(peer_weight)`) stay matched to `pure`! Keep original `t1_sham` intact for backwards compatibility.
   - Add unit test asserting `sham_wkeep` changes donor IDs while matching `pure`'s exact `peer_weight` distribution (`torch.equal` on sorted/slot weights).
4. **P2 — Protected-path test**: In `test_protected_files_zero_diff`, compare `744ff24..HEAD` when `744ff24` exists in git history (still skipping cleanly if git/commit unavailable).

## Verification Before Finishing
1. Run `pytest -q hegelkv/tests/test_v4_track1.py` — ALL tests must pass.
2. Run a tiny 2-step smoke of `run_track1.py --regime r6_v4 --synthetic` and verify `effective_use_o_inner is False` and `portal_warmup_steps < steps`.
3. Commit ONLY the 3 whitelisted files on `v4/track1-asym-portal` with message `v4(track1): fix R6 capability/warmup reporting and add weight-preserving sham`.
