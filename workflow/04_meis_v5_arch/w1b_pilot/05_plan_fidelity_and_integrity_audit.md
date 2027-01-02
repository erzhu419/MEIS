# MEIS v5 Week-1b — Plan Fidelity, Integrity & Failure-Disclosure Audit

- **Branch / Code HEAD**: `meis-v5-hegel-attention` @ `f719ec3` (`origin/meis-v5-hegel-attention`)
- **Authorization**: Turn-2 ruling `workflow/04_meis_v5_arch/w1_regime_s/03_web_turn2_reply.md` (`APPROVE_WEEK1B_THREE_ARM_REPAIR_PILOT — RETAIN_C4 — HOLD_12_SLOT_RERUN — REGIME_M_HOLD — PAPER_OFF`)
- **Audit Scope**: Verifies implementation fidelity against Turn-2 requirements, independent code audit, test/runtime integrity, zero-diff frozen boundaries, and honest disclosure of every unmet gate.

## 1. Turn-2 Plan-vs-Reality Fidelity Matrix

| Turn-2 Requirement | Status | Concrete Evidence / Verification |
| --- | :---: | --- |
| 3 arms (`full_causal`, `direct_ptr`, `c4_rtr`), `seed=501`, fresh from scratch, `512` updates, base-240 4-digit codes preserved | **EXACT** | `meis_v5/train_week1b.py:26–30`; `t246353–t246358` (`step=1..512`, `len(updates_log)=512` verified per arm). |
| Per-update mix: `1` FineWeb (`4096`) + `16` F1 std + `8` F1 iso + `32` F2 (`M1:12/M2:8/M3:4/M4:4/M5:4`) + `16` F3 (`8 typed/8 learned`) = `73` worlds, `216` answer labels | **EXACT** | `train_week1b.py:36–63` (`assert len(worlds) == 72 and _answer_count(worlds) == 216`); verified in `tierL_w1b_pass1.md`. |
| Loss weights `0.25 text + 0.0 synth_ntp + 0.45 answer (teacher-routed) + 0.20 route + 0.10 valid + 0.0 cf`, independent denominators | **EXACT** | `train_week1b.py:28–29, 66–114`; natural inference never uses ground-truth route labels (`arms.py:478–480`). |
| P0-1 fix: stage-wise route CE (`mean` over applicable stages), gold-bucket aux fine CE during training, suppress F2/F3 binding CE | **EXACT** (1 deferred diagnostic note) | `arms.py:485–525`; `forward_train_batch` uses exact 3-stage mean with aux fine CE. Legacy `forward_sample` diagnostic discrepancy logged as `L1-03` (deferred to avoid breaking legacy test). |
| P0-2 fix: decouple `policy_eligible` from `valid_targets = [r.is_valid_gt]` + sequence-preserving header encoder + 2-round inter-header relational self-attention | **EXACT** | `f3_atms_revision.py:162–181`; `arms.py:185–206, 246–257, 304–317, 352–387, 487–489`. Identical encoder shared across `direct_ptr` and `c4_rtr`. |
| P0-3 fix: explicit `NULL` terminal action + learned `null_value` (`NO_SUPPORT`) | **EXACT** | `arms.py:259–263, 389–412, 467–481, 518–525, 552–559`. |
| `direct_ptr` fairness: retains 16-terminal `F1 isolated` restriction (`12.11%` ceiling) | **EXACT** | Observed `direct_ptr` `f1_isolated = 0.125` (`nb_iso = 0.125`, `0.0 pp` delta). |
| Compute cap `<= 3.0 GPU-h`, charged `96u` resumable canary first on `jtl110gpu` (`node007` excluded) | **EXACT** | Canary `t246353–t246355` (`0.1399h` spent, `H_forecast_exact=0.7364h`) -> resumed `t246356–t246358` -> **actual 3-arm total `0.7049 GPU-h`** (`4.26×` headroom). |
| Scheduled dev evals at `[64, 128, 256, 512]` on `128` dev families (`dev_seed=202702`, `split="dev"`), NO 16K/32K sweeps, separate F3 event `bal` vs 21-decision `joint` | **EXACT** | All `4 × 3 = 12` `*_step_*.json` artifacts saved under `workflow/04_meis_v5_arch/w1b_pilot/results/`. |
| Minor modification: `L1-01` / `L1-02` / `L1-05` post-Tier-L fixes | **MODIFIED (FIX)** | `train_week1b.py` updated for exact `arm_H_forecast` and post-eval `.opt.pt` metadata refresh preserving pre-eval RNG; `run_codex_build.sh` git mode restored (`100644`). |
| Deferred item: `L1-04` per-row CUDA sync batching | **DEFERRED** | Monitored at `t_75 = 1.975s / 2.058s / 0.646s` vs `5.273 s/u` budget limit (`>2.5×` headroom). |

## 2. Independent Audit & Verification Receipts

- **Tier-L Pass 1 (`read-only` Codex `gpt-6.3-astra @ ultra`)**: `workflow/04_meis_v5_arch/w1b_pilot/reports/tierL_w1b_pass1.md` -> **`VERDICT: PASS_P0_ZERO`** (`0` P0, `3` P1, `2` P2).
- **Pytest on `jtl311linux`**:
  - Pre-fix `t246351`: `87 passed in 49.12s` (`-W error -p no:anyio`).
  - Post-fix `t246352` (commit `f719ec3`): **`87 passed in 47.11s`** (`-W error -p no:anyio`, zero warnings/regressions).
- **Runtime Causality & Replay Integrity (All `12/12` Dev Evaluations)**:
  - `G0` future/cross-doc invariance: **`PASS` (`12/12`)**, `c4_rtr rejected_payload_max_abs_diff = 0.0` at every checkpoint (`64/128/256/512`).
  - `G1` raw-ID replay parity: **`PASS` (`12/12`)**, `max_abs_diff = 0.0` at every checkpoint.
  - Telemetry: all `3/3` final runs logged valid NVML `GPU-...` UUIDs and peak temperatures (`65/68/72°C`); `peak_vram_mib <= 5,580 MiB (5.45 GiB < 10.8 GiB)`.
- **Zero-Diff Boundary Check (Verified Pre-Commit)**:
  - Frozen `remapkv/`, `hegelkv/`, `paper*/`, `phase*/`, Week-1a archive `workflow/04_meis_v5_arch/w1_regime_s/`, and `meis_v5/*.py` (during Turn-3 forensic/dossier step): **0 diff**.

## 3. Mechanism Activation & Honest Failure Disclosure

- **Confirmed Active Mechanisms**:
  - `c4_rtr` Pass-1 -> Pass-2 adaptive resolution: `pass1_binding_hit_rate = 1.000` across `f1_std_d1`, `f1_std_d2`, and `f1_isolated` (`384/384`); **`f1_isolated = 0.562` vs `nb_iso = 0.117` (`+44.5 pp` causal drop; peak `0.625` at `u=256`)**.
  - Teacher-routed value copying: `oracle_route = 1.000` on BOTH `c4_rtr` and `direct_ptr` (up from `0.000` in Week-1a!); `F2_ctrl M6 = 1.000` on both.
  - Hard quarantine & `valid` head: `cls_err = 0, stale = 0, col = 0` on `typed` tier (`2,688` events/arm); `F3 typed bal = 0.988 / 0.996`; `F3 learned bal = 0.902 / 0.890` (`rest = 1.000`, `surv = 0.957 / 0.992`).
- **Explicitly Disclosed Unmet Gates & Residual Failures (NOT Concealed)**:
  1. **`c4_rtr` `P3 = False` (`f1_std = 0.172, f1_reord = 0.172 < 0.50`)** and **`P4 = False` (`f1_isolated = 0.562 < 0.70`)**: Forensic probe `t246362` proves `bHit = 1.000` on all 384 F1 samples, while 2-page bucket routing (`self.q1(_pool_ids(summaries, embedding))`) is near chance (**`bkt = 0.500 / 0.516 / 0.531`**, **`mean_gold_bucket_prob = 0.5001 / 0.5003 / 0.5016`**). Additionally, on `f1_std`, conditional terminal accuracy given the right bucket is still rising (**`t|bkt = 0.313 (d1) / 0.379 (d2)`**), unlike `f1_isolated` (`1.000`) and `f2_M4` (`1.000`).
  2. **`c4_rtr` `F2_e2e` cliff (`M1 = M2 = 0.992` -> `M3/M4/M5 = 0.672, M6 = 0.680, M7 = 0.648`)**: Entirely explained by 2-page bucket routing (**`bkt = 0.680`, `p_gold = 0.5112`, `t|bkt = 1.000`**). The zero-training `f2_M4_no_binding` diagnostic produced **identical** accuracy (`0.672 -> 0.672`, `bkt = 0.680 -> 0.680`, `p_gold = 0.5112 -> 0.5112`), **disproving** the earlier hypothesis that forward Pass-1 `binding()` noise caused the `M4` cliff.
  3. **`F3 learned aliasing` blind (`c4_rtr = 0.500, direct_ptr = 0.516; joint = 0.000`)**: Raw emitted header payload (`f3_dv_000000`, node `C`, len `11`) confirms clause-group tokens sit at positions **`7` and `10`** (`distance = 3`), outside `Conv1d(d, d, 3, padding=1)` receptive fields before mean-pooling. Validity probabilities are indistinguishable between step 1 (`C = A ∨ B`, valid) and step 2 (`C = A ∧ B`, invalid): `c4_rtr` `vC = 0.4517 vs 0.4543` (`abs = 0.273 vs 0.281`); `direct_ptr` `vC = 0.6960 vs 0.6849` (`abs = 0.109 vs 0.141`). This also depresses `typed_alias_s1` (`0.727 / 0.891`) via false `NULL` abstentions.
  4. **`full_causal` `P1 = False` (`f2_M1 = 0.008`)**: Not collapsed — on `f2_M1` it reached **`tok_acc = 0.230`, `answer_nll = 3.0625`** (down from `ln(240) = 5.4806`, diverse predictions), indicating slower global-attention copy induction under `512u`.
  5. **`force_k16 = 0.000` and `payload_budget_2 = 0.062–0.078`**: Out-of-distribution at inference because Week-1b trains value readers exclusively on `k=1` teacher-routed spans (or `NULL`).
  6. **Minor artifact observation**: In `c4_rtr` `f3_learned_alias`, `04_w1b_routing_forensics.json` (single-sample BF16) records `(0.7266 + 0.2812)/2 = 0.5039`, vs `0.500` in batched `step_512.json` (BF16 batch boundary rounding).

## 4. Operational Status

- `HOLD_12_SLOT_RERUN` (active pending Turn-3 ruling).
- `REGIME_M_HOLD`.
- `PAPER_OFF`.
