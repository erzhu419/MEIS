# Neon Surgical Harness Prompt — Track 6 Cycle-1 P0/P1 Fixes (Native R2 Persistence Activation + Shortcut Control)

Respond strictly in **English**.

Read `workflow/03_meis_v4/reports/02_tierL_wave2_audit.md` for full exact file:line citations before editing.

## Strict File Whitelist (ZERO Edits Outside This List!)
- `hegelkv/v4/track6_m3_revival.py`
- `hegelkv/v4/run_track6.py`
- `hegelkv/tests/test_v4_track6.py`
- `workflow/03_meis_v4/reports/fix_t6_cycle1_report.md`

**FORBIDDEN**: Do NOT touch `remapkv/`, `paper*/`, `phase*/`, `hegelkv/interface.py`, `hegelkv/__init__.py`, `hegelkv/modules/`, `hegelkv/quotient/`, `hegelkv/sota_bench/`, `hegelkv/executor.py`, `hegelkv/train_eval.py`, `hegelkv/r6_qwen_adapter.py`, or any other Track file.

## Required Fixes
1. **P0 — Native R2 persistence activated `0/361,552` train & `0/39,040` eval events**:
   - Root cause verified in Tier-L audit: `direct_prob` exceeded `0.964` on every test `OBSERVE` (short-circuiting persistence/CUSUM), and native commit labels negatively supervised `OBSERVE` prefixes as ineligible (so `OBSERVE` entered pending only `2/2,400` train and `0/96` test events!).
   - Fix cleanly in the Track 6 native R2 adapter (`track6_m3_revival.py` / `run_track6.py`):
     1. Separate **candidate observation eligibility** supervision (`OBSERVE` prefixes + binding cues = eligible `1`, distractors/noise = ineligible `0`, derived strictly from public syntax in training loss ONLY — zero label/syntax cheat leaked outside training!) from **durable commitment** supervision (authoritative binding updates OR the 3rd consecutive corroborating `OBSERVE` = commit `1`; single spike / `BAB` / quoted / hypothetical / rejected = commit `0`).
     2. Reserve the direct-authority bypass strictly for authoritative binding cues (e.g., regularize `direct_net` toward `0` on `OBSERVE` candidates during training and initialize `direct_net` bias conservatively so `OBSERVE` flows through the pending/CUSUM persistence stage!).
     3. Verify `BAB` breaks consecutive matching and resets incompatible pending evidence, while `BBB` accumulates 3 consecutive matching observations and commits via persistence!
     4. Log explicit native R2 diagnostics in `run_track6.py`: `native_observe_pending_count`, `native_three_way_match_count`, `native_persistence_commit_count`, `native_bbb_commit_rate`, `native_bab_reject_rate`, and `native_persistence_ablation_logit_diff` (max/mean logit diff when forcing `persistence=0` at eval — must be strictly nonzero for `t6_m3_revived_full`!).
     5. Add a deterministic CPU unit test proving held-out native R2 `BBB` fires persistence (`native_persistence_commit_count > 0`, `native_persistence_ablation_logit_diff > 0`), while `BAB` is rejected by persistence.
2. **P1 — Coordinate shortcut & missing episode metric**:
   - Vary/randomize the orthogonal surface rotation across matched train/test episodes (or use disjoint episode-level rotations inside `M3_Condition7_Noise1000`) AND add an explicit `abs_coord_baseline_acc` control (1D optimal abs-coordinate rule fitted on training draws) logged in `run_track6.py` output. Verify `abs_coord_baseline_acc` fails cleanly on noise / rotated cues while `t6_m3_revived_full` succeeds.
   - Add `episode_false_commit_rate = (alpha[:, :1000] >= 0.5).any(-1).float().mean()` over polarity streams (excluding the operative flip) in `run_track6.py` for `cond7_noise1000`.
3. **P2 — `test_protected_paths_against_baseline` guard**:
   - Keep the frozen-path guard against `744ff24`.
   - Restrict any auxiliary sibling check strictly to Wave 1 files (do NOT fail on sibling Wave 2 files under `hegelkv/v4/`).
   - Skip gracefully (`pytest.skip`) when `.git` is unavailable.

## Verification & Delivery
1. Run `python3 -m pytest -q hegelkv/tests/test_v4_track6.py` (CPU; 100% pass).
2. Run a 100-step CPU smoke of `run_track6.py --suite r2_native --arm t6_m3_revived_full --steps 100 --eval-lens 4096 --device cpu` (or shortest valid config if 4K > 30s; report exact timing!) verifying `native_persistence_commit_count > 0` and `native_persistence_ablation_logit_diff > 0`, plus a 2-step smoke of `--suite cond7_noise1000`.
3. Write `workflow/03_meis_v4/reports/fix_t6_cycle1_report.md` summarizing the root-cause fix, before/after native R2 persistence diagnostics, and exact test results.
4. Commit cleanly on `v4/track6-m3-revival` (single English commit, NO checkpoints/logs). Do NOT push or merge.
