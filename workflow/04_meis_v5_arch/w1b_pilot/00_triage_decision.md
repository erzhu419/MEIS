# MEIS v5 Week-1b — Turn-2 Triage Decision

- **Source Review**: `workflow/04_meis_v5_arch/w1_regime_s/03_web_turn2_reply.md` (`meis-v5-hegel-attn-gpt`, `6.3 Astra Pro` max, `0` downgrade, `358.1s`, verified on `a2324efde8e9a541db9dabda5ec31f488c65c6f6`)
- **Verdict**: **`APPROVE_WEEK1B_THREE_ARM_REPAIR_PILOT — RETAIN_C4 — HOLD_12_SLOT_RERUN — REGIME_M_HOLD — PAPER_OFF`**
- **Scope**: Preserve Week-1a archive (`workflow/04_meis_v5_arch/w1_regime_s/`) and ALL frozen MEIS v1–v4 / `Assumption-Agent` paths untouched (`0` diff).

## 1. Accepted Forensic Corrections & P0 Bug Triage

1. **Loss-denominator correction (ACCEPTED)**: Week-1a dossier overstated "53× gradient drowning" from raw token counts. `train_regime_s.py` normalizes each loss component by its own denominator. The true copy-induction blocker (alongside `91.7–99.0%` `<pad>` starvation / `8,320` answer tokens) is **unrouted copy supervision**: at `tHit = 0.094` and `A = 240`, `P(Y = V | V) = 0.094 + 0.906/240 = 9.78%`, rewarding the decoder for ignoring the memory interface.
2. **P0-1 — Asymmetric / Missing Route Supervision (`arms.py`, ACCEPTED)**:
   - `c2_fixed` inspects only the first 8 physical terminals on F1 (~50% coverage ceiling) and gets zero route loss when the target falls outside its shortlist.
   - `c4_rtr` omits fine-terminal CE on missed buckets, so learning to enter the correct bucket can transiently *increase* reported route loss by `~ln(8) = 2.08`.
   - **Fix**: Independent stage-wise route CE (`mean(L_bind, L_bucket, L_terminal)` over applicable stages), training-only gold-bucket fine CE (`supervise_fine_on_gold_bucket=True`), suppress artificial binding CE on direct-key tasks (`F2`, `F3`, where no genuine intermediate binding records exist), and keep `c2_fixed` binding CE even on terminal shortlist miss.
3. **P0-2 — Corrupted Learned-Tier F3 Labels & Header Transitivity (`contracts.py`, `f3_atms_revision.py`, `arms.py`, ACCEPTED)**:
   - Learned-tier F3 sets `eligible_mask = (True, ...)` and `arms.py` reused it as BCE `valid_targets`. Mixing `typed`/`learned` 50/50 without decoupling would teach the classifier that every revoked record is valid.
   - **Fix**: Decouple `policy_eligible` (verified ATMS closure + public query scope/entity filter on typed tier; all-True on learned tier) from `valid_targets = [r.is_valid_gt for r in records]` (training BCE & eval metrics only, NEVER read by forward policy!). Replace bag-of-embeddings header encoding with sequence-preserving intra-header encoding + **2-round payload-blind inter-header relational self-attention** (`d_addr=128`, shared identically across `direct_ptr` and `c4_rtr`) so transitive revocations (`A -> B -> C`) and clause grouping are expressible.
4. **P0-3 — Missing Explicit `NULL` Action for F3 Aliasing (`arms.py`, ACCEPTED)**:
   - In `C = A ∧ B` (`A` revoked, `B` alive), a forced terminal read exposes `B`'s payload with the same canonical role as `C`, violating identifiability.
   - **Fix**: Add explicit `NULL` terminal logit (`softmax(s_1..s_K, s_null)`) + learned `NO_SUPPORT` value vector (`self.null_value`, `[1, d_model]`) fed into `cross_attention` whenever `NULL` wins or zero records are eligible; supervise unsupported worlds with `NULL`.

## 2. Verified Week-1b 3-Arm Pilot Math & Guardrails

- **Arms & Seed**: `full_causal`, `direct_ptr`, `c4_rtr`, seed `501`, fresh from scratch, `512` updates, base-240 4-digit alphabet preserved, NO `c2_fixed`, NO extra cross-attention layer, NO relative position bias (deferred to conditional B3 rescue).
- **Exact Answer Labels per Update**:
  - `16` F1 std × `4` = `64`
  - `8` F1 isolated × `1` = `8`
  - `32` F2 (`M1:12, M2:8, M3:4, M4:4, M5:4`, `M6:0, M7:0`) × `4` = `128`
  - `16` F3 (`8 typed + 8 learned`, cycling all 8 cases & 21 legal `(case, step)` pairs) × `1` = `16`
  - **Total = `216` answer labels/update** (`110,592` total; `98,304` 4-digit code labels = `12.8×` Week-1a!).
- **Loss**: `0.25 text + 0.0 synth_ntp + 0.45 answer + 0.20 route + 0.10 valid + 0.0 cf` (independent denominators). Training-only teacher-routed copy supervision (`encode(gold_terminal)` if supported else `null_value`); natural inference uses predicted route exclusively.
- **Direct-Pointer Fairness & Ceiling**: `direct_ptr` shares the identical header relational encoder and `null_value` parameters with `c4_rtr`, and on `F1 isolated_access` still inspects ONLY the 16 terminal headers (never `resolver`), preserving the `12.11%` simultaneous-access ceiling.
- **Compute Cap**: `<= 3.0 GPU-h` total (`2.25 GPU-h` training = `<= 5.273 s/update` avg across 3 arms × 512 updates + `0.75 GPU-h` eval/overhead). `96`-update charged resumable canary first on `jtl110gpu` (`node007` excluded).
- **Gates (`P1–P7`, `128` dev families, `dev_seed=202702`, updates `[64, 128, 256, 512]`, NO 16K/32K sweeps)**: Evaluate both F3 event-level balanced accuracy AND original 21-decision whole-family exact accuracy separately.
- **Execution Order**: Build via Codex `gpt-6.3-astra @ ultra` -> `pytest` on `jtl311linux` -> Tier-L Pass 1 (`read-only` Codex `gpt-6.3-astra @ ultra`) -> Planning review -> `96u` charged GPU canary on `jtl110gpu`.

## 3. Tier-L Pass 1 Disposition (`PASS_P0_ZERO`)

- **Report**: `workflow/04_meis_v5_arch/w1b_pilot/reports/tierL_w1b_pass1.md` (`read-only` Codex `gpt-6.3-astra @ ultra`, `0` P0s, `3` P1s, `2` P2s).
- **Pytest**: `t246351` (`jtl311linux`, `-W error -p no:anyio`) **`87 passed in 49.12s`**.
- **Itemized Disposition**:
  - **`L1-01` (P1, FIXED)**: `train_week1b.py` `budget(step)` now computes `arm_H_forecast` and conservative 3-arm `H_forecast = 3 * arm_H_forecast + overhead_gpu_h`; explicit `--updates 96` charged canaries always finish step 96 so aggregate cross-arm `sum(H_spent_i) + 416 * sum(t_75_i)/3600 + H_rem_eval` is exact.
  - **`L1-02` (P1, FIXED)**: `train_week1b.py` refreshes `.opt.pt` after every scheduled dev eval (preserving pre-eval `rng`) so resumed runs retain `last_dev_step`, `last_dev_gates`, `peak_vram_mib`, `allocated_wall_sec`, and `last_eval_wall_sec`.
  - **`L1-03` (P1, DEFERRED)**: Affects only legacy single-sample `forward_sample` route diagnostic (changing it breaks `test_backbone_and_causality.py:318–334`); Week-1b `forward_train_batch` already uses exact 3-stage mean with gold-bucket auxiliary fine CE.
  - **`L1-04` (P2, MONITORED)**: Per-row `.tolist()` / `int(argmax())` syncs in routing — measure directly against `5.273 s/update` during the charged `96u` canary on `jtl110gpu`.
  - **`L1-05` (P2, FIXED)**: Restored `run_codex_build.sh` git mode (`100644`).
